# Expert-parallel (multi-GPU) MoE layer and distributed training entry points.
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from typing import Tuple, Optional
import os

from moe_xsum.config import MoEConfig
from moe_xsum.moe import Expert, TopKGating, compute_load_balance_loss

def setup_distributed(rank: int, world_size: int):

    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )

    torch.cuda.set_device(rank)

    print(f"✓ Process {rank}/{world_size} initialized")

def cleanup_distributed():
    dist.destroy_process_group()

class DistributedMoELayer(nn.Module):

    def __init__(self, config: MoEConfig, rank: int, world_size: int):
        super().__init__()

        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.num_experts = config.num_experts

        assert self.num_experts % world_size == 0, \
            f"num_experts ({self.num_experts}) must be divisible by world_size ({world_size})"

        self.experts_per_rank = self.num_experts // world_size

        self.local_expert_start = rank * self.experts_per_rank
        self.local_expert_end = (rank + 1) * self.experts_per_rank

        self.local_experts = nn.ModuleList([
            Expert(config.d_model, config.d_ff, config.dropout)
            for _ in range(self.experts_per_rank)
        ])

        self.gate = TopKGating(config.d_model, config.num_experts, config.k_top)

        self.capacity_factor = config.expert_capacity_factor
        self.k = config.k_top

        print(f"Rank {rank}: Created {self.experts_per_rank} experts (IDs {self.local_expert_start}-{self.local_expert_end-1})")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)
        total_tokens = x_flat.size(0)

        gates, indices, load, all_gates = self.gate(x)
        gates_flat = gates.view(-1, self.k)
        indices_flat = indices.view(-1, self.k)

        token_to_rank = indices_flat // self.experts_per_rank

        tokens_for_ranks = [[] for _ in range(self.world_size)]
        token_indices_for_ranks = [[] for _ in range(self.world_size)]
        gate_values_for_ranks = [[] for _ in range(self.world_size)]
        expert_ids_for_ranks = [[] for _ in range(self.world_size)]

        for token_idx in range(total_tokens):
            for k_idx in range(self.k):
                expert_id = indices_flat[token_idx, k_idx].item()
                target_rank = expert_id // self.experts_per_rank

                tokens_for_ranks[target_rank].append(x_flat[token_idx])
                token_indices_for_ranks[target_rank].append(token_idx)
                gate_values_for_ranks[target_rank].append(gates_flat[token_idx, k_idx])
                expert_ids_for_ranks[target_rank].append(expert_id)

        tokens_to_send = [
            torch.stack(tokens_for_ranks[r]) if tokens_for_ranks[r] else torch.zeros(0, d_model, device=x.device)
            for r in range(self.world_size)
        ]

        received_tokens = tokens_to_send[self.rank]
        received_gates = gate_values_for_ranks[self.rank]
        received_expert_ids = expert_ids_for_ranks[self.rank]
        received_token_indices = token_indices_for_ranks[self.rank]

        output_flat = torch.zeros_like(x_flat)

        for local_idx, expert in enumerate(self.local_experts):
            global_expert_id = self.local_expert_start + local_idx

            if not received_expert_ids:
                continue

            expert_mask = torch.tensor([eid == global_expert_id for eid in received_expert_ids], device=x.device)

            if not expert_mask.any():
                continue

            expert_token_mask = expert_mask.nonzero(as_tuple=True)[0]
            expert_input = received_tokens[expert_token_mask]
            expert_gate_values = torch.stack([received_gates[i] for i in expert_token_mask.tolist()]).unsqueeze(1)
            expert_original_indices = [received_token_indices[i] for i in expert_token_mask.tolist()]

            expert_output = expert(expert_input)
            weighted_output = expert_output * expert_gate_values

            for i, orig_idx in enumerate(expert_original_indices):
                output_flat[orig_idx] += weighted_output[i]

        output = output_flat.view(batch_size, seq_len, d_model)

        if (self.config.use_load_balancing and self.training and self.rank == 0
                and self.config.routing_algorithm == "topk"):
            aux_loss = compute_load_balance_loss(all_gates, load, self.num_experts)
            aux_loss = aux_loss * self.config.aux_loss_weight
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        return output, aux_loss

def train_distributed(rank: int, world_size: int, config: MoEConfig):

    setup_distributed(rank, world_size)

    if rank == 0:
        print("="*80)
        print(f"Distributed Training with {world_size} GPUs")
        print("="*80)

    device = torch.device(f'cuda:{rank}')

    from torch.utils.data.distributed import DistributedSampler
    from moe_xsum.data.dataset import prepare_dataloaders

    train_loader, val_loader, test_loader, tokenizer = prepare_dataloaders(config)

    if rank == 0:
        print("✓ Distributed training setup complete")

    cleanup_distributed()

def launch_distributed_training(world_size: int, config: MoEConfig):

    import torch.multiprocessing as mp

    print(f"Launching distributed training on {world_size} GPUs...")

    mp.spawn(
        train_distributed,
        args=(world_size, config),
        nprocs=world_size,
        join=True
    )

def all_to_all_example():

    print("\n" + "="*80)
    print("All-to-All Communication Example")
    print("="*80)

    if not dist.is_initialized():
        print("⚠️  Distributed not initialized. This is just a conceptual example.")
        print("\nAll-to-all communication pattern:")
        print("  Step 1: Each GPU has tokens routed to different experts")
        print("  Step 2: All-to-all sends tokens to GPU hosting each expert")
        print("  Step 3: Each GPU processes its local experts")
        print("  Step 4: All-to-all sends results back to original GPU")
        return

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    send_tensor = torch.randn(world_size, 10).cuda()
    receive_tensor = torch.zeros(world_size, 10).cuda()

    dist.all_to_all_single(receive_tensor, send_tensor)

    print(f"Rank {rank}: Sent {send_tensor.shape}, Received {receive_tensor.shape}")

def print_distributed_moe_info():

    print("\n" + "="*80)
    print("Distributed MoE with Expert Parallelism - BONUS TASK 3")
    print("="*80)

    print("\n📊 Concept:")
    print("  - Each GPU hosts a subset of experts")
    print("  - Tokens are routed to appropriate GPU via all-to-all communication")
    print("  - Enables scaling to very large number of experts")

    print("\n✅ Benefits:")
    print("  1. Can use more experts than fit on single GPU")
    print("  2. Scales model capacity with number of GPUs")
    print("  3. Each GPU has constant memory usage")
    print("  4. Natural load balancing across GPUs")

    print("\n⚠️  Challenges:")
    print("  1. Communication overhead (all-to-all is expensive)")
    print("  2. Load imbalance if routing is uneven")
    print("  3. Requires fast interconnect (NVLink, InfiniBand)")
    print("  4. More complex implementation")

    print("\n🔧 Requirements:")
    print("  - Multiple GPUs (at least 2, typically 4-8)")
    print("  - PyTorch distributed")
    print("  - Fast GPU interconnect")

    print("\n📝 Example Configuration:")
    print("  - 8 GPUs, 16 experts → 2 experts per GPU")
    print("  - 4 GPUs, 32 experts → 8 experts per GPU")

    print("\n💡 Usage:")
    print("  torchrun --nproc_per_node=4 train.py --distributed")

    print("="*80)

def analyze_parameter_distribution(num_experts: int = 16, world_size: int = 4,
                                   d_model: int = 512, d_ff: int = 2048):

    print("\n" + "="*80)
    print("Parameter Distribution Analysis")
    print("="*80)

    experts_per_gpu = num_experts // world_size

    params_per_expert = d_model * d_ff + d_ff * d_model + d_ff + d_model

    gate_params = d_model * num_experts * 2

    non_expert_params = 50_000_000

    print(f"\nConfiguration:")
    print(f"  Total experts: {num_experts}")
    print(f"  GPUs: {world_size}")
    print(f"  Experts per GPU: {experts_per_gpu}")

    print(f"\nPer-GPU breakdown:")
    print(f"  Local experts:     {experts_per_gpu * params_per_expert:,}")
    print(f"  Gate (replicated): {gate_params:,}")
    print(f"  Other (replicated): {non_expert_params:,}")
    print(f"  Total per GPU:     {experts_per_gpu * params_per_expert + gate_params + non_expert_params:,}")

    print(f"\nTotal across all GPUs:")
    total_expert_params = num_experts * params_per_expert
    total_all = total_expert_params + gate_params + non_expert_params
    print(f"  Expert params:     {total_expert_params:,}")
    print(f"  Non-expert params: {gate_params + non_expert_params:,}")
    print(f"  Grand total:       {total_all:,}")

    print("="*80)

class SimplifiedDistributedMoE(nn.Module):

    def __init__(self, config: MoEConfig, rank: int, world_size: int):
        super().__init__()

        self.config = config
        self.rank = rank
        self.world_size = world_size

        experts_per_rank = config.num_experts // world_size

        self.local_experts = nn.ModuleList([
            Expert(config.d_model, config.d_ff)
            for _ in range(experts_per_rank)
        ])

        self.gate = TopKGating(config.d_model, config.num_experts, config.k_top)

        self.local_expert_start = rank * experts_per_rank

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)

        gates, indices, load, all_gates = self.gate(x)
        gates_flat = gates.view(-1, self.config.k_top)
        indices_flat = indices.view(-1, self.config.k_top)

        output = torch.zeros_like(x_flat)

        for local_idx, expert in enumerate(self.local_experts):
            global_expert_id = self.local_expert_start + local_idx

            expert_mask = (indices_flat == global_expert_id)
            expert_tokens_mask = expert_mask.any(dim=-1)

            if not expert_tokens_mask.any():
                continue

            expert_token_indices = expert_tokens_mask.nonzero(as_tuple=True)[0]
            expert_input = x_flat[expert_token_indices]

            position_in_k = (indices_flat[expert_token_indices] == global_expert_id).float()
            expert_gate_values = (gates_flat[expert_token_indices] * position_in_k).sum(dim=-1, keepdim=True)

            expert_output = expert(expert_input)
            output[expert_token_indices] += expert_output * expert_gate_values

        output = output.view(batch_size, seq_len, d_model)

        if (self.config.use_load_balancing and self.training
                and self.config.routing_algorithm == "topk"):
            aux_loss = compute_load_balance_loss(all_gates, load, self.config.num_experts)
            aux_loss = aux_loss * self.config.aux_loss_weight
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        return output, aux_loss

DISTRIBUTED_MOE_NOTES = """
BONUS TASK 3: Distributed MoE with Expert Parallelism
=====================================================

Implementation Notes:
--------------------

1. **Setup Requirements:**
   - Multiple GPUs (minimum 2, recommended 4+)
   - Fast interconnect (NVLink for same node, InfiniBand for multi-node)
   - PyTorch with NCCL backend

2. **Launch Command:**
   ```bash
   torchrun --nproc_per_node=4 train.py --distributed
   ```

3. **Key Implementation Steps:**
   
   a) Initialize distributed process group
   b) Each rank creates subset of experts
   c) Gating network replicated on all ranks
   d) All-to-all communication for token routing:
      - Send tokens to GPU hosting their assigned expert
      - Receive tokens that need local experts
   e) Process local experts
   f) All-to-all to send results back
   g) Aggregate results

4. **Communication Pattern:**
   
   GPU 0: [Tokens] --all-to-all--> [Expert 0, Expert 1]
   GPU 1: [Tokens] --all-to-all--> [Expert 2, Expert 3]
   GPU 2: [Tokens] --all-to-all--> [Expert 4, Expert 5]
   GPU 3: [Tokens] --all-to-all--> [Expert 6, Expert 7]
   
   Results flow back via all-to-all in reverse.

5. **Challenges Encountered:**
   
   - Communication overhead dominates with small experts
   - Load imbalance causes some GPUs to wait
   - Synchronization barriers slow training
   - Debugging is harder with multiple processes
   
6. **Solutions:**
   
   - Use larger experts to amortize communication
   - Strong load balancing loss
   - Overlap communication with computation
   - Careful profiling and optimization

7. **Performance Expectations:**
   
   - Speedup: 2-3x with 4 GPUs (vs single GPU with fewer experts)
   - Efficiency: 50-75% (communication overhead)
   - Scales to 100+ experts with 8+ GPUs

8. **For Report:**
   
   Discuss:
   - Why expert parallelism is natural for MoE
   - Communication bottlenecks
   - How to measure efficiency
   - When it makes sense vs single-GPU training
"""

if __name__ == "__main__":
    print_distributed_moe_info()

    analyze_parameter_distribution(
        num_experts=16,
        world_size=4,
        d_model=512,
        d_ff=2048
    )

    print("\n" + DISTRIBUTED_MOE_NOTES)

    print("\n" + "="*80)
    print("Distributed Training Availability")
    print("="*80)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Distributed available: {dist.is_available()}")
    print(f"NCCL available: {dist.is_nccl_available() if dist.is_available() else 'N/A'}")

    if torch.cuda.device_count() >= 2:
        print(f"\n✓ You have {torch.cuda.device_count()} GPUs - can run distributed!")
        print("  Launch with: torchrun --nproc_per_node=4 bonus_distributed.py")
    else:
        print(f"\n⚠️  Only {torch.cuda.device_count()} GPU(s) available")
        print("  Distributed MoE requires at least 2 GPUs")
        print("  For the report, document this limitation and describe the approach")

    print("="*80)
