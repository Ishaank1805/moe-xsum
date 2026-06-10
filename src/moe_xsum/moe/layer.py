# The sparse MoE layer that replaces a transformer feed-forward block.
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from typing import Tuple, Optional
from ..config import MoEConfig
from .experts import Expert
from .routing import TopKGating, HashRouting
from .load_balancing import compute_load_balance_loss

class SparseMoELayer(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.d_model = config.d_model
        self.k = config.k_top if config.routing_algorithm == "topk" else 1

        self._lora_shared = False
        if config.use_lora_experts:
            if getattr(config, "lora_share_base", True):
                from .lora import SharedBaseLoRAExperts
                self.experts = SharedBaseLoRAExperts(
                    config.num_experts,
                    config.d_model,
                    config.d_ff,
                    config.lora_r,
                    config.lora_alpha,
                    config.dropout,
                )
                self._lora_shared = True
            else:
                from .lora import LoRAExpert
                self.experts = nn.ModuleList([
                    LoRAExpert(
                        config.d_model,
                        config.d_ff,
                        config.lora_r,
                        config.lora_alpha
                    )
                    for _ in range(config.num_experts)
                ])
        else:
            self.experts = nn.ModuleList([
                Expert(config.d_model, config.d_ff, config.dropout)
                for _ in range(config.num_experts)
            ])

        if config.routing_algorithm == "topk":
            self.gate = TopKGating(config.d_model, config.num_experts, config.k_top)
        elif config.routing_algorithm == "hash":
            self.gate = HashRouting(config.d_model, config.num_experts)
        else:
            raise ValueError(f"Unknown routing algorithm: {config.routing_algorithm}")

        self.use_load_balancing = bool(
            config.use_load_balancing and config.routing_algorithm == "topk"
        )
        if config.use_load_balancing and config.routing_algorithm != "topk":
            warnings.warn(
                f"use_load_balancing=True is ignored for routing_algorithm="
                f"'{config.routing_algorithm}': the load-balancing auxiliary loss "
                f"only applies to learned (top-k) routing. Hash routing does not "
                f"use load balancing (its aux loss is always 0).",
                stacklevel=2,
            )

        self.capacity_factor = config.expert_capacity_factor

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = x.shape

        x_flat = x.view(-1, d_model)
        total_tokens = x_flat.size(0)

        gates, indices, load, all_gates = self.gate(x)

        gates_flat = gates.view(-1, self.k)
        indices_flat = indices.view(-1, self.k)

        tokens_per_expert = total_tokens / self.num_experts
        capacity = int(tokens_per_expert * self.capacity_factor * self.k)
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
            expert_indices_for_tokens = indices_flat[expert_token_indices]

            position_in_k = (expert_indices_for_tokens == expert_id).float()

            expert_gate_values = (expert_gates * position_in_k).sum(dim=-1, keepdim=True)

            if self._lora_shared:
                expert_output = self.experts(expert_input, expert_id)
            else:
                expert_output = self.experts[expert_id](expert_input)

            weighted_output = expert_output * expert_gate_values
            output[expert_token_indices] += weighted_output

        output = output.view(batch_size, seq_len, d_model)

        if self.use_load_balancing and self.training:
            aux_loss = compute_load_balance_loss(all_gates, load, self.num_experts)
            aux_loss = aux_loss * self.config.aux_loss_weight
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        return output, aux_loss

    def get_expert_usage(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, indices, load, _ = self.gate(x)
            return load

def print_moe_layer_info(moe_layer: SparseMoELayer):

    total_params = sum(p.numel() for p in moe_layer.parameters())
    expert_params = sum(p.numel() for p in moe_layer.experts.parameters())
    gate_params = sum(p.numel() for p in moe_layer.gate.parameters())

    print("\n" + "="*60)
    print("MoE Layer Information")
    print("="*60)
    print(f"Number of Experts:     {moe_layer.num_experts}")
    print(f"Routing Algorithm:     {moe_layer.config.routing_algorithm}")
    print(f"Top-k:                 {moe_layer.k}")
    print(f"Capacity Factor:       {moe_layer.capacity_factor}")
    print(f"Total Parameters:      {total_params:,}")
    print(f"Expert Parameters:     {expert_params:,}")
    print(f"Gate Parameters:       {gate_params:,}")
    print(f"Params per Expert:     {expert_params // moe_layer.num_experts:,}")
    print("="*60)
