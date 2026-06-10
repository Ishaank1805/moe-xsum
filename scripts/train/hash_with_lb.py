# Bonus 1: hash routing (load balancing is a no-op for hash).
import torch
import json
import sys
import os
from datetime import datetime

from moe_xsum.paths import setup_all_directories, HASH_WITH_LB_DIR, OUTPUTS_DIR

setup_all_directories()

print("="*80)
print("MODEL 8: BONUS 1 - Hash WITH Load Balancing (SPEED OPTIMIZED)")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Device: CPU")
print(f"Output directory: {HASH_WITH_LB_DIR}")
print("="*80)

from moe_xsum.config import MoEConfig
from moe_xsum.training.trainer import train_moe_model
from moe_xsum.inference import batch_generate_summaries
from moe_xsum.evaluation.metrics import evaluate_all_metrics, save_evaluation_results

quick_mode = '--quick' in sys.argv

if quick_mode:
    print("\n⚡ QUICK MODE (Testing)")
    config = MoEConfig(
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        num_experts=4,
        k_top=2,
        batch_size=1,
        num_epochs=1,
        routing_algorithm="hash",
        use_load_balancing=True,
        use_subset=True,
        subset_size=10,
        use_mixed_precision=False
    )
    num_test = 5
else:
    print("\n🔥 FULL MODE (SPEED OPTIMIZED - FULL DATASET)")
    config = MoEConfig(
        d_model=384,
        n_heads=6,
        n_layers=4,
        d_ff=1536,
        num_experts=4,
        k_top=2,
        batch_size=32,
        num_epochs=3,
        routing_algorithm="hash",
        use_load_balancing=True,
        use_mixed_precision=True,
        gradient_accumulation_steps=2,
        use_subset=False
    )
    num_test = None

print(f"\nConfiguration:")
print(f"  Mode: {'QUICK' if quick_mode else 'FULL'}")
print(f"  Routing: Hash")
print(f"  Load Balancing: requested={config.use_load_balancing}, but N/A for hash (aux loss forced to 0)")
print(f"  Training: {'10 samples' if quick_mode else '204,045 samples (FULL dataset)'}")
print(f"  Testing: {num_test if num_test else '11,334 samples (full)'}")
print(f"  Model: {config.d_model}d, {config.n_layers}L, {config.num_experts}E, {config.num_epochs} epochs")
print(f"  Batch: {config.batch_size} × {config.gradient_accumulation_steps} = {config.batch_size * config.gradient_accumulation_steps}")
print(f"  Mixed Precision: {config.use_mixed_precision}")
print(f"  Speed Optimizations: Smaller model + mixed precision + larger batch")
print("-"*80)

print("\nStarting training on FULL dataset with speed optimizations...")
model, tokenizer, test_loader = train_moe_model(
    config, HASH_WITH_LB_DIR
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nGenerating summaries on {num_test if num_test else '11,334'} test samples...")
predictions, references, sources = batch_generate_summaries(
    model, tokenizer, test_loader, device, num_samples=num_test
)

print(f"✓ Generated {len(predictions)} summaries")

print("\nEvaluating Hash WITH Load Balancing...")
metrics = evaluate_all_metrics(predictions, references, sources)

save_evaluation_results(
    metrics, predictions, references, sources,
    HASH_WITH_LB_DIR, 'hash_with_lb'
)

with open(os.path.join(OUTPUTS_DIR, 'model_08_hash_with_lb.json'), 'w') as f:
    json.dump({'hash_with_lb': metrics}, f, indent=2)

print("\n" + "="*80)
print("✅ MODEL 8 COMPLETE: Hash WITH LB (FULL DATASET)")
print("="*80)
print(f"Approach: Speed-optimized from-scratch model")
print(f"Trained on: 204,045 samples (100% of full dataset)")
print(f"Evaluated on: {len(predictions)} samples (full test set)")
print(f"Model: {config.d_model}d, {config.n_layers}L, {config.num_experts}E, {config.num_epochs} epochs")
print(f"ROUGE-1: {metrics['ROUGE-1']:.2f}")
print(f"ROUGE-2: {metrics['ROUGE-2']:.2f}")
print(f"ROUGE-L: {metrics['ROUGE-L']:.2f}")
print(f"BERTScore: {metrics['BERTScore-F1']:.4f}")
print(f"\nResults saved to: {OUTPUTS_DIR}/model_08_hash_with_lb.json")
print(f"Model saved to: {HASH_WITH_LB_DIR}/best_model.pt")
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
