# Baseline: instruction-tune a Llama model on XSum with PEFT.
import torch
import json
import sys
import os
import gc
from datetime import datetime

from moe_xsum.paths import setup_all_directories, LLAMA_DIR, BASELINES_DIR, OUTPUTS_DIR

setup_all_directories()

os.makedirs(OUTPUTS_DIR, exist_ok=True)

torch.cuda.empty_cache()
gc.collect()

print("="*80)
print("MODEL 3: LLAMA-1B + LoRA")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    free_mem = torch.cuda.mem_get_info()[0] / 1e9
    print(f"Free Memory: {free_mem:.2f} GB")
else:
    print("Device: CPU")
print(f"Output directory: {LLAMA_DIR}")
print("="*80)

from moe_xsum.baselines import instruction_tune_llama, generate_from_causal_lm
from moe_xsum.evaluation.metrics import evaluate_all_metrics, save_evaluation_results

quick_mode = '--quick' in sys.argv

num_train = 20 if quick_mode else None
num_test = 10 if quick_mode else None
num_epochs = 1 if quick_mode else 3

print(f"\nMode: {'QUICK' if quick_mode else 'FULL'}")
print(f"Training samples: {num_train if num_train else '204,045 (full)'}")
print(f"Test samples: {num_test if num_test else '11,334 (full)'}")
print(f"Epochs: {num_epochs}")
print(f"Quantization: 4-bit (enables full dataset on 11GB GPU)")
print("-"*80)

model, tokenizer = instruction_tune_llama(
    model_name="meta-llama/Llama-3.2-1B-Instruct",
    output_dir=LLAMA_DIR,
    num_train_samples=num_train,
    num_epochs=num_epochs
)

if model is None:
    print("\n⚠️  Llama failed to load. Saving empty results.")
    with open(os.path.join(OUTPUTS_DIR, 'model_03_llama.json'), 'w') as f:
        json.dump({'Llama-1B-LoRA': {'error': 'Model failed to load'}}, f, indent=2)
    sys.exit(1)

torch.cuda.empty_cache()
gc.collect()

print(f"\nGenerating summaries on {num_test if num_test else '11,334'} test samples...")
predictions, references, sources = generate_from_causal_lm(
    model, tokenizer, num_samples=num_test
)

print("\nEvaluating Llama-LoRA...")
metrics = evaluate_all_metrics(predictions, references, sources)

save_evaluation_results(
    metrics, predictions, references, sources,
    BASELINES_DIR,
    'Llama-1B-LoRA'
)

with open(os.path.join(OUTPUTS_DIR, 'model_03_llama.json'), 'w') as f:
    json.dump({'Llama-1B-LoRA': metrics}, f, indent=2)

print("\n" + "="*80)
print("✅ MODEL 3 COMPLETE: Llama-1B-LoRA")
print("="*80)
print(f"Trained on: {num_train if num_train else '204,045'} samples")
print(f"Evaluated on: {len(predictions)} samples")
print(f"ROUGE-1: {metrics['ROUGE-1']:.2f}")
print(f"ROUGE-2: {metrics['ROUGE-2']:.2f}")
print(f"ROUGE-L: {metrics['ROUGE-L']:.2f}")
print(f"BERTScore: {metrics['BERTScore-F1']:.4f}")
print(f"\nResults saved to: {OUTPUTS_DIR}/model_03_llama.json")
print(f"Output directory: {LLAMA_DIR}")
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
