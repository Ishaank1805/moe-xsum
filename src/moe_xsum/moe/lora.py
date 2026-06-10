# LoRA-based experts (independent and shared-base) and a parameter comparison.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from ..config import MoEConfig

class LoRAExpert(nn.Module):

    def __init__(self, d_model: int, d_ff: int, lora_r: int = 16,
                 lora_alpha: int = 32, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha

        self.fc1_base = nn.Linear(d_model, d_ff)
        self.fc2_base = nn.Linear(d_ff, d_model)

        self.lora_A_fc1 = nn.Linear(d_model, lora_r, bias=False)
        self.lora_B_fc1 = nn.Linear(lora_r, d_ff, bias=False)

        self.lora_A_fc2 = nn.Linear(d_ff, lora_r, bias=False)
        self.lora_B_fc2 = nn.Linear(lora_r, d_model, bias=False)

        self.scaling = lora_alpha / lora_r

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self._init_lora_weights()

    def _init_lora_weights(self):
        nn.init.kaiming_uniform_(self.lora_A_fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_fc1.weight)

        nn.init.kaiming_uniform_(self.lora_A_fc2.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_fc2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        h = self.fc1_base(x)
        h_lora = self.lora_B_fc1(self.lora_A_fc1(x)) * self.scaling
        h = h + h_lora

        h = self.activation(h)
        h = self.dropout(h)

        output = self.fc2_base(h)
        output_lora = self.lora_B_fc2(self.lora_A_fc2(h)) * self.scaling
        output = output + output_lora

        output = self.dropout(output)

        return output

    def count_parameters(self):

        base_params = sum(p.numel() for p in [
            self.fc1_base.weight, self.fc1_base.bias,
            self.fc2_base.weight, self.fc2_base.bias
        ])

        lora_params = sum(p.numel() for p in [
            self.lora_A_fc1.weight, self.lora_B_fc1.weight,
            self.lora_A_fc2.weight, self.lora_B_fc2.weight
        ])

        return {
            'base': base_params,
            'lora': lora_params,
            'total': base_params + lora_params
        }

class SparseMoELayerLoRA(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()

        assert config.use_lora_experts, "Config must have use_lora_experts=True"

        self.config = config
        self.num_experts = config.num_experts
        self.k = config.k_top if config.routing_algorithm == "topk" else 1

        self.experts = nn.ModuleList([
            LoRAExpert(
                config.d_model,
                config.d_ff,
                config.lora_r,
                config.lora_alpha,
                config.dropout
            )
            for _ in range(config.num_experts)
        ])

        if config.routing_algorithm == "topk":
            from .routing import TopKGating
            self.gate = TopKGating(config.d_model, config.num_experts, config.k_top)
        else:
            from .routing import HashRouting
            self.gate = HashRouting(config.d_model, config.num_experts)

        self.use_load_balancing = bool(
            config.use_load_balancing and config.routing_algorithm == "topk"
        )

        self.capacity_factor = config.expert_capacity_factor

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)

        gates, indices, load, all_gates = self.gate(x)
        gates_flat = gates.view(-1, self.k)
        indices_flat = indices.view(-1, self.k)

        tokens_per_batch = batch_size * seq_len
        capacity = int((tokens_per_batch / self.num_experts) * self.capacity_factor * self.k)
        capacity = max(capacity, 4)

        output = torch.zeros_like(x_flat)

        for expert_id in range(self.num_experts):
            expert_mask = (indices_flat == expert_id)
            expert_tokens_mask = expert_mask.any(dim=-1)

            if not expert_tokens_mask.any():
                continue

            expert_token_indices = expert_tokens_mask.nonzero(as_tuple=True)[0]

            if len(expert_token_indices) > capacity:
                perm = torch.randperm(len(expert_token_indices), device=x.device)
                expert_token_indices = expert_token_indices[perm[:capacity]]

            expert_input = x_flat[expert_token_indices]
            expert_gates = gates_flat[expert_token_indices]
            expert_indices = indices_flat[expert_token_indices]

            position_in_k = (expert_indices == expert_id).float()
            expert_gate_values = (expert_gates * position_in_k).sum(dim=-1, keepdim=True)

            expert_output = self.experts[expert_id](expert_input)
            weighted_output = expert_output * expert_gate_values
            output[expert_token_indices] += weighted_output

        output = output.view(batch_size, seq_len, d_model)

        if self.use_load_balancing and self.training:
            from .load_balancing import compute_load_balance_loss
            aux_loss = compute_load_balance_loss(all_gates, load, self.num_experts)
            aux_loss = aux_loss * self.config.aux_loss_weight
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        return output, aux_loss

class SharedBaseLoRAExperts(nn.Module):

    def __init__(self, num_experts: int, d_model: int, d_ff: int,
                 lora_r: int = 16, lora_alpha: int = 32, dropout: float = 0.1):
        super().__init__()

        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.scaling = lora_alpha / lora_r

        self.fc1_base = nn.Linear(d_model, d_ff)
        self.fc2_base = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        self.lora_A_fc1_experts = nn.ModuleList([
            nn.Linear(d_model, lora_r, bias=False)
            for _ in range(num_experts)
        ])
        self.lora_B_fc1_experts = nn.ModuleList([
            nn.Linear(lora_r, d_ff, bias=False)
            for _ in range(num_experts)
        ])

        self.lora_A_fc2_experts = nn.ModuleList([
            nn.Linear(d_ff, lora_r, bias=False)
            for _ in range(num_experts)
        ])
        self.lora_B_fc2_experts = nn.ModuleList([
            nn.Linear(lora_r, d_model, bias=False)
            for _ in range(num_experts)
        ])

        self.activation = nn.ReLU()

        for i in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A_fc1_experts[i].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_fc1_experts[i].weight)
            nn.init.kaiming_uniform_(self.lora_A_fc2_experts[i].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_fc2_experts[i].weight)

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:

        h = self.fc1_base(x)
        h_lora = self.lora_B_fc1_experts[expert_id](
            self.lora_A_fc1_experts[expert_id](x)
        ) * self.scaling
        h = h + h_lora

        h = self.activation(h)
        h = self.dropout(h)

        output = self.fc2_base(h)
        output_lora = self.lora_B_fc2_experts[expert_id](
            self.lora_A_fc2_experts[expert_id](h)
        ) * self.scaling
        output = output + output_lora

        output = self.dropout(output)

        return output

    def count_total_parameters(self):

        base_params = sum(p.numel() for p in [
            self.fc1_base.weight, self.fc1_base.bias,
            self.fc2_base.weight, self.fc2_base.bias
        ])

        lora_per_expert = sum(p.numel() for p in [
            self.lora_A_fc1_experts[0].weight,
            self.lora_B_fc1_experts[0].weight,
            self.lora_A_fc2_experts[0].weight,
            self.lora_B_fc2_experts[0].weight
        ])

        total_lora = lora_per_expert * self.num_experts
        total = base_params + total_lora

        return {
            'base_shared': base_params,
            'lora_per_expert': lora_per_expert,
            'total_lora': total_lora,
            'total': total
        }

def compare_expert_parameters():

    print("\n" + "="*80)
    print("Plain Experts vs Shared-Base LoRA Experts (full MoE block)")
    print("="*80)

    from .experts import Expert

    d_model = 768
    d_ff = 3072
    lora_r = 8
    lora_alpha = 16
    num_experts = 4

    plain_block = sum(
        sum(p.numel() for p in Expert(d_model, d_ff).parameters())
        for _ in range(num_experts)
    )

    shared = SharedBaseLoRAExperts(num_experts, d_model, d_ff, lora_r, lora_alpha)
    shared_counts = shared.count_total_parameters()
    shared_block = shared_counts['total']

    print(f"\nConfiguration: d_model={d_model}, d_ff={d_ff}, "
          f"num_experts={num_experts}, lora_r={lora_r}")

    print(f"\nPlain experts (×{num_experts}):           {plain_block:,} params")
    print(f"Shared-base LoRA experts:")
    print(f"  Shared base FFN (once):          {shared_counts['base_shared']:,}")
    print(f"  LoRA adapters/expert:            {shared_counts['lora_per_expert']:,}")
    print(f"  LoRA adapters (×{num_experts}):             {shared_counts['total_lora']:,}")
    print(f"  Total:                           {shared_block:,} params")

    saving = plain_block - shared_block
    print(f"\nReduction in expert params:        {saving:,}")
    print(f"Savings:                           {100*saving/plain_block:.1f}%")
    print("(Note: this is the saving on the MoE *expert* parameters; whole-model "
          "savings are smaller because attention/embeddings dominate.)")
    print("="*80)
