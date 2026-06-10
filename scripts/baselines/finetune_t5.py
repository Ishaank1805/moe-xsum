# Baseline: fine-tune a T5 encoder-decoder on XSum.
import torch
import json
import sys
import os
from datetime import datetime

from moe_xsum.paths import setup_all_directories, T5_DIR, BASELINES_DIR, OUTPUTS_DIR

setup_all_directories()

print("="*80)
print("MODEL 2: T5-BASE + LoRA")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Device: CPU")
print(f"Output directory: {T5_DIR}")
print("="*80)

from moe_xsum.baselines import finetune_t5_lora, generate_from_seq2seq
from moe_xsum.evaluation.metrics import evaluate_all_metrics, save_evaluation_results

quick_mode = '--quick' in sys.argv

num_train = 20 if quick_mode else None
num_test = 10 if quick_mode else None
num_epochs = 1 if quick_mode else 3

print(f"\nMode: {'QUICK' if quick_mode else 'FULL'}")
print(f"Training samples: {num_train if num_train else '204,045 (full)'}")
print(f"Test samples: {num_test if num_test else '11,334 (full)'}")
print(f"Epochs: {num_epochs}")
print("-"*80)

model, tokenizer = finetune_t5_lora(
    model_name="google-t5/t5-base",
    output_dir=T5_DIR,
    num_train_samples=num_train,
    num_epochs=num_epochs
)

print("\nGenerating summaries...")
predictions, references, sources = generate_from_seq2seq(
    model, tokenizer, num_samples=num_test
)

print("\nEvaluating T5-LoRA...")
metrics = evaluate_all_metrics(predictions, references, sources)

save_evaluation_results(
    metrics, predictions, references, sources,
    BASELINES_DIR,
    'T5-LoRA'
)

with open(os.path.join(OUTPUTS_DIR, 'model_02_t5.json'), 'w') as f:
    json.dump({'T5-LoRA': metrics}, f, indent=2)

print("\n" + "="*80)
print("✅ MODEL 2 COMPLETE: T5-LoRA")
print("="*80)
print(f"Trained on: {num_train if num_train else '204,045'} samples")
print(f"Evaluated on: {num_test if num_test else '11,334'} samples")
print(f"ROUGE-1: {metrics['ROUGE-1']:.2f}")
print(f"ROUGE-2: {metrics['ROUGE-2']:.2f}")
print(f"ROUGE-L: {metrics['ROUGE-L']:.2f}")
print(f"BERTScore: {metrics['BERTScore-F1']:.4f}")
print(f"\nResults saved to: {OUTPUTS_DIR}/model_02_t5.json")
print(f"Output directory: {T5_DIR}")
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
