# Baseline: run BART-large-XSum inference on the test set.
import torch
import json
import sys
import os
from datetime import datetime

from moe_xsum.paths import setup_all_directories, BASELINES_DIR, BART_DIR, OUTPUTS_DIR

setup_all_directories()

print("="*80)
print("MODEL 1: BART BASELINE (Inference Only)")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Device: CPU")
print(f"Output directory: {BART_DIR}")
print("="*80)

from moe_xsum.baselines import run_bart_inference
from moe_xsum.evaluation.metrics import evaluate_all_metrics, save_evaluation_results

quick_mode = '--quick' in sys.argv
num_samples = 10 if quick_mode else None

print(f"\nMode: {'QUICK (10 samples)' if quick_mode else 'FULL (11,334 samples)'}")
print("-"*80)

output_file = os.path.join(BART_DIR, 'bart_results.txt')
predictions, references, sources = run_bart_inference(
    num_samples=num_samples,
    output_file=output_file
)

print("\nEvaluating BART...")
metrics = evaluate_all_metrics(predictions, references, sources)

save_evaluation_results(
    metrics, predictions, references, sources,
    BASELINES_DIR, 'BART'
)

model_results_file = os.path.join(OUTPUTS_DIR, 'model_01_bart.json')
with open(model_results_file, 'w') as f:
    json.dump({'BART': metrics}, f, indent=2)

print("\n" + "="*80)
print("✅ MODEL 1 COMPLETE: BART")
print("="*80)
print(f"ROUGE-1: {metrics['ROUGE-1']:.2f}")
print(f"ROUGE-2: {metrics['ROUGE-2']:.2f}")
print(f"ROUGE-L: {metrics['ROUGE-L']:.2f}")
print(f"BERTScore: {metrics['BERTScore-F1']:.4f}")
print(f"\nResults saved to: {model_results_file}")
print(f"Output directory: {BART_DIR}")
print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
