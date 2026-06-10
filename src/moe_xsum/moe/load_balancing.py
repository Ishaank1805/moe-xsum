# Switch-Transformer load-balancing loss and a per-expert load tracker.
import torch

def compute_load_balance_loss(
    gates: torch.Tensor,
    load: torch.Tensor,
    num_experts: int
) -> torch.Tensor:

    importance = gates.mean(dim=(0, 1))

    total_tokens = load.sum()
    load_fraction = load / (total_tokens + 1e-9)

    loss = (importance * load_fraction).sum() * num_experts

    return loss

class LoadBalanceTracker:

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self.reset()

    def reset(self):
        self.total_load = torch.zeros(self.num_experts)
        self.num_updates = 0

    def update(self, load: torch.Tensor):
        self.total_load += load.cpu()
        self.num_updates += 1

    def get_stats(self):
        if self.num_updates == 0:
            return {}

        avg_load = self.total_load / self.num_updates

        mean = avg_load.mean()
        std = avg_load.std()
        cv = std / (mean + 1e-9)

        max_load = avg_load.max()
        min_load = avg_load.min()
        imbalance_ratio = max_load / (mean + 1e-9)

        return {
            'mean_load': mean.item(),
            'std_load': std.item(),
            'cv': cv.item(),
            'max_load': max_load.item(),
            'min_load': min_load.item(),
            'imbalance_ratio': imbalance_ratio.item()
        }

    def print_stats(self):
        stats = self.get_stats()
        if not stats:
            print("No statistics available")
            return

        print("\n" + "="*60)
        print("Load Balancing Statistics")
        print("="*60)
        print(f"Mean Load:          {stats['mean_load']:.2f}")
        print(f"Std Dev:            {stats['std_load']:.2f}")
        print(f"Coefficient of Var: {stats['cv']:.4f}")
        print(f"Max Load:           {stats['max_load']:.2f}")
        print(f"Min Load:           {stats['min_load']:.2f}")
        print(f"Imbalance Ratio:    {stats['imbalance_ratio']:.4f}")
        print("="*60)
