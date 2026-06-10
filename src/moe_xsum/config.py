# Dataclass configuration and preset builders for all models and experiments.
from dataclasses import dataclass
from typing import Optional
import os

try:
    from moe_xsum.paths import OUTPUTS_DIR, CACHE_DIR
except ImportError:
    OUTPUTS_DIR = "./runs/outputs"
    CACHE_DIR = "./runs/cache"

@dataclass
class MoEConfig:

    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 6
    d_ff: int = 3072
    dropout: float = 0.1
    max_seq_length: int = 1024
    max_summary_length: int = 128
    vocab_size: int = 50265

    num_experts: int = 4
    expert_capacity_factor: float = 1.25
    k_top: int = 2
    routing_algorithm: str = "topk"

    aux_loss_weight: float = 0.01
    use_load_balancing: bool = True

    batch_size: int = 8
    learning_rate: float = 5e-5
    num_epochs: int = 3
    warmup_steps: int = 500
    gradient_clip: float = 1.0
    weight_decay: float = 0.01

    expert_dropout: float = 0.3
    standard_dropout: float = 0.1

    use_mixed_precision: bool = True
    use_gradient_accumulation: bool = True
    gradient_accumulation_steps: int = 2

    init_scale: float = 0.1

    use_gqa: bool = False
    num_kv_heads: int = 2
    use_lora_experts: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_share_base: bool = True
    use_distributed: bool = False
    world_size: int = 1
    rank: int = 0

    output_dir: str = OUTPUTS_DIR
    log_interval: int = 200
    eval_interval: int = 1000
    save_interval: int = 1000

    beam_size: int = 4
    length_penalty: float = 2.0
    no_repeat_ngram_size: int = 3

    dataset_name: str = "EdinburghNLP/xsum"
    use_subset: bool = False
    subset_size: int = 1000

    def __post_init__(self):
        assert self.routing_algorithm in ["topk", "hash"]
        assert self.d_model % self.n_heads == 0
        if self.use_gqa:
            assert self.n_heads % self.num_kv_heads == 0
        if self.routing_algorithm == "hash":
            self.k_top = 1

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, config_dict):
        return cls(**config_dict)

    def save(self, path: str):
        import json
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str):
        import json
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))

def get_base_config():
    return MoEConfig(
        d_model=768,
        n_heads=12,
        n_layers=4,
        d_ff=3072,
        num_experts=4,
        batch_size=16,
        num_epochs=3,
        learning_rate=5e-5,
        use_mixed_precision=True,
        gradient_accumulation_steps=2
    )

def get_small_config():
    return MoEConfig(
        d_model=256, n_heads=4, n_layers=2, d_ff=512,
        num_experts=4, batch_size=8, num_epochs=2,
        use_subset=True, subset_size=1000
    )

def get_bonus1_configs():
    base = get_base_config()

    return {
        'topk_with_lb': MoEConfig(**{**base.to_dict(), 'routing_algorithm': 'topk', 'use_load_balancing': True}),
        'topk_without_lb': MoEConfig(**{**base.to_dict(), 'routing_algorithm': 'topk', 'use_load_balancing': False}),
        'hash_with_lb': MoEConfig(**{**base.to_dict(), 'routing_algorithm': 'hash', 'use_load_balancing': True}),
        'hash_without_lb': MoEConfig(**{**base.to_dict(), 'routing_algorithm': 'hash', 'use_load_balancing': False}),
    }

if __name__ == "__main__":
    from moe_xsum.paths import setup_all_directories
    setup_all_directories()

    config = get_base_config()

    print("="*80)
    print("HYBRID BART+MoE Configuration")
    print("="*80)
    print(f"\nArchitecture:")
    print(f"  d_model: {config.d_model} (BART-base)")
    print(f"  n_heads: {config.n_heads}")
    print(f"  n_layers: {config.n_layers} (reduced from 6)")
    print(f"  num_experts: {config.num_experts} (reduced from 8)")

    print(f"\nTraining:")
    print(f"  epochs: {config.num_epochs} (only 3 needed!)")
    print(f"  batch_size: {config.batch_size}")
    print(f"  learning_rate: {config.learning_rate}")

    print(f"\nSpeed vs Quality:")
    print(f"  Time per model: ~3-4 hours (vs 50h from scratch)")
    print(f"  Expected ROUGE: ~30-35 (vs 0 from scratch 384d)")
    print(f"  Total pipeline: ~25-30 hours (vs 150h original)")

    print("\n✓ Hybrid config ready!")
