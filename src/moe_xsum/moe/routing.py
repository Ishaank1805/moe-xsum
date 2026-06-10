# Token routing algorithms: top-k token-choice gating and hash routing.
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class TopKGating(nn.Module):

    def __init__(self, d_model: int, num_experts: int, k: int = 2):
        super().__init__()
        self.wg = nn.Linear(d_model, num_experts, bias=False)
        self.wnoise = nn.Linear(d_model, num_experts, bias=False)
        self.k = k
        self.num_experts = num_experts

        nn.init.normal_(self.wg.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.wnoise.weight, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = x.shape

        x_float = x.float()

        logits = self.wg(x_float)

        if self.training:
            noise_std = F.softplus(self.wnoise(x_float))
            noise = torch.randn_like(logits) * noise_std
            logits = logits + noise

        gates = F.softmax(logits, dim=-1)

        top_k_gates, top_k_indices = torch.topk(gates, self.k, dim=-1)

        top_k_gates = top_k_gates / (top_k_gates.sum(dim=-1, keepdim=True) + 1e-9)

        expert_mask = torch.zeros(
            batch_size, seq_len, self.num_experts,
            device=x.device, dtype=x.dtype
        )
        expert_mask.scatter_(2, top_k_indices, 1.0)

        load = expert_mask.sum(dim=(0, 1))

        top_k_gates = top_k_gates.to(x.dtype)

        return top_k_gates, top_k_indices, load, gates

class HashRouting(nn.Module):

    def __init__(self, d_model: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model

        self.hash_proj = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.hash_proj.weight, mean=0.0, std=0.1)
        self.hash_proj.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = x.shape

        hash_values = self.hash_proj(x).squeeze(-1)

        expert_indices = (hash_values.abs() * 12345).long() % self.num_experts
        expert_indices = expert_indices.unsqueeze(-1)

        gates = torch.ones(batch_size, seq_len, 1, device=x.device, dtype=x.dtype)

        expert_mask = torch.zeros(
            batch_size, seq_len, self.num_experts,
            device=x.device, dtype=x.dtype
        )
        expert_mask.scatter_(2, expert_indices, 1.0)

        load = expert_mask.sum(dim=(0, 1))

        all_gates = expert_mask.clone()

        return gates, expert_indices, load, all_gates
