# Merge per-model result files into a single summary.
import os
import json
from datetime import datetime

from moe_xsum.paths import setup_all_directories, OUTPUTS_DIR, FINAL_RESULTS_DIR, REPORT_TEMPLATE

setup_all_directories()

print("="*80)
print("COMBINING ALL MODEL RESULTS")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

all_results = {}
missing = []

model_files = [
    ('model_01_bart.json', 'BART'),
    ('model_02_t5.json', 'T5-LoRA'),
    ('model_03_llama.json', 'Llama-1B-LoRA'),
    ('model_04_moe_topk.json', 'MoE-TopK'),
    ('model_05_moe_hash.json', 'MoE-Hash'),
    ('model_06_topk_with_lb.json', 'topk_with_lb'),
    ('model_07_topk_without_lb.json', 'topk_without_lb'),
    ('model_08_hash_with_lb.json', 'hash_with_lb'),
    ('model_09_hash_without_lb.json', 'hash_without_lb'),
    ('model_10_standard_mha.json', 'Standard-MHA'),
    ('model_11_lora_experts.json', 'MoE-LoRA-Experts'),
]

print("\nLoading results...")
for filename, model_name in model_files:
    filepath = os.path.join(OUTPUTS_DIR, filename)
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)
            all_results.update(data)
        print(f"  ✓ {model_name}")
    else:
        print(f"  ✗ {model_name} - {filepath} not found")
        missing.append(model_name)

print(f"\nLoaded {len(all_results)} models")

if missing:
    print(f"\n⚠️  Missing {len(missing)} models:")
    for m in missing:
        print(f"    - {m}")

with open(os.path.join(OUTPUTS_DIR, 'all_results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n✓ Saved combined results: ./outputs/all_results.json")

if len(all_results) > 0:
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)

    from moe_xsum.evaluation.metrics import compare_models
    compare_models(all_results)

    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)

    from moe_xsum.visualization import plot_full_comparison
    plot_full_comparison(all_results, FINAL_RESULTS_DIR)
    print("✓ Visualizations: ./outputs/final_results/")

    print("\n" + "="*80)
    print("GENERATING REPORT TEMPLATE")
    print("="*80)

    from moe_xsum.experiments.run_all import generate_report_template
    quick_mode = any(os.path.exists(f'./outputs/model_0{i}_*.json') for i in range(1, 10))
    report = generate_report_template(all_results, quick_mode)

    with open(REPORT_TEMPLATE, 'w') as f:
        f.write(report)
    print("✓ Report template: ./outputs/report_template.md")

print("\n" + "="*80)
print("✅ RESULTS COMBINED!")
print("="*80)
print(f"\nTotal models: {len(all_results)}")
print(f"Missing models: {len(missing)}")
print(f"\nOutputs:")
print(f"  - ./outputs/all_results.json")
print(f"  - ./outputs/report_template.md")
print(f"  - ./outputs/final_results/ (visualizations)")
print("\nNext steps:")
print("  1. Review report_template.md")
print("  2. Complete human evaluation")
print("  3. Upload to HuggingFace: python upload_to_hf.py")
print("  4. Convert report to PDF")
print("  5. Push to GitHub")
print("="*80)
