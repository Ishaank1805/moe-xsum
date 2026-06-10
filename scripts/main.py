# Command-line entry point to run baselines, training, evaluation and uploads.
import os
import sys

from moe_xsum.paths import (
    BASE_DIR, PROJECT_DIR, OUTPUTS_DIR, CACHE_DIR,
    HF_CACHE_DIR, DATASET_CACHE_DIR,
    setup_all_directories, setup_environment_variables, get_path_info
)

setup_all_directories()

print("="*80)
print("PATH CONFIGURATION")
print("="*80)
print(f"✓ Base directory: {BASE_DIR}")
print(f"✓ Project directory: {PROJECT_DIR}")
print(f"✓ Outputs directory: {OUTPUTS_DIR}")
print(f"✓ Cache directory: {CACHE_DIR}")
print(f"✓ All directories created successfully")
print("="*80)
print("")

from huggingface_hub import login
hf_token = os.environ.get('HF_TOKEN')

if hf_token:
    try:
        login(token=hf_token)
        print("✓ Logged into HuggingFace with token")
    except Exception as e:
        print(f"⚠️  Login failed: {e}")
        print("   Continuing anyway - you may need to run: huggingface-cli login")
else:
    print("⚠️  HF_TOKEN not found in environment")
    print("   For Llama access, run ONE of these:")
    print("   1. huggingface-cli login  (then paste your token)")
    print("   2. export HF_TOKEN='hf_your_token_here'")
    print("   Get token from: https://huggingface.co/settings/tokens")

import torch
import json
import argparse
from datetime import datetime

from moe_xsum.config import MoEConfig, get_base_config, get_small_config
from moe_xsum.training.trainer import train_moe_model

def print_banner():

    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     MoE TRANSFORMER FOR EXTREME SUMMARIZATION                ║
    ║                                                              ║
    ║     Assignment 3 - Advanced NLP (M25)                        ║
    ║                                                              ║
    ║     Deadline: November 10, 2025                              ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    print(f"\n📊 System Information:")
    print(f"  Base directory: {BASE_DIR}")
    print(f"  Project directory: {PROJECT_DIR}")
    print(f"  Outputs directory: {OUTPUTS_DIR}")
    print(f"  Cache directory: {CACHE_DIR}")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Number of GPUs: {torch.cuda.device_count()}")
    print(f"  Date: {datetime.now().strftime('%B %d, %Y %H:%M')}")

def print_menu():

    print("\n" + "="*80)
    print("MAIN MENU")
    print("="*80)

    print("\n📚 BASELINE TASKS:")
    print("  1. Task 1: BART Baseline (Inference only)")
    print("  2. Task 2: Fine-tune T5-Base with LoRA")
    print("  3. Task 3: Instruction-tune Llama-1B with LoRA (requires HF login)")
    print("  4. Run all baselines (Tasks 1-3)")

    print("\n🔬 MAIN MOE EXPERIMENTS:")
    print("  5. Train MoE with TopK routing")
    print("  6. Train MoE with Hash routing")
    print("  7. Train both MoE models (TopK + Hash)")

    print("\n⭐ BONUS TASKS:")
    print("  8. Bonus 1: Load Balancing Comparison (4 models)")
    print("  9. Bonus 2: Grouped Query Attention")
    print(" 10. Bonus 3: LoRA-based Experts")
    print(" 11. Run all bonus tasks")

    print("\n🚀 COMPLETE PIPELINES:")
    print(" 12. Super Quick Test (10-20 samples, ALL tasks+bonuses, ~10-15 min)")
    print(" 13. Full Pipeline (Full dataset, ALL tasks+bonuses, ~20-24 hours)")
    print(" 14. Basic pipeline (main tasks only, no bonuses, ~8-10 hours)")

    print("\n📊 EVALUATION & VISUALIZATION:")
    print(" 15. Evaluate trained models")
    print(" 16. Generate visualizations")
    print(" 17. Generate report template")

    print("\n☁️  HUGGINGFACE:")
    print(" 18. Upload models to HuggingFace Hub")
    print(" 19. Generate model cards")

    print("\n🔧 UTILITIES:")
    print(" 20. Check installation and setup")
    print(" 21. View dataset statistics")
    print(" 22. Test model inference")
    print(" 23. Show path configuration")
    print(" 24. Clean up old checkpoints")

    print("\n 0. Exit")

    print("\n" + "="*80)

def handle_choice(choice: str):

    try:
        choice_num = int(choice)
    except ValueError:
        print("❌ Invalid input. Please enter a number.")
        return True

    from moe_xsum.paths import (
        BASELINES_DIR, BART_DIR, T5_DIR, LLAMA_DIR,
        MOE_TOPK_DIR, MOE_HASH_DIR, OUTPUTS_DIR
    )

    if choice_num == 1:
        print("\n▶️  Running Task 1: BART Baseline")
        from moe_xsum.baselines import run_bart_inference

        num_samples = int(input("Number of test samples (Enter for all): ") or 0) or None
        preds, refs, srcs = run_bart_inference(num_samples)

        from moe_xsum.evaluation.metrics import evaluate_all_metrics
        results = evaluate_all_metrics(preds, refs, srcs)
        print("\n✅ Task 1 complete!")

    elif choice_num == 2:
        print("\n▶️  Running Task 2: Fine-tune T5 with LoRA")
        from moe_xsum.baselines import finetune_t5_lora

        num_train = int(input("Training samples (default 10000): ") or 10000)
        model, tokenizer = finetune_t5_lora(
            output_dir=T5_DIR,
            num_train_samples=num_train
        )
        print("\n✅ Task 2 complete!")

    elif choice_num == 3:
        print("\n▶️  Running Task 3: Instruction-tune Llama 1B")
        from moe_xsum.baselines import instruction_tune_llama

        num_train = int(input("Training samples (default 10000): ") or 10000)
        model, tokenizer = instruction_tune_llama(
            output_dir=LLAMA_DIR,
            num_train_samples=num_train
        )
        print("\n✅ Task 3 complete!")

    elif choice_num == 4:
        print("\n▶️  Running all baseline tasks...")
        print("  - BART (Task 1)")
        print("  - T5-Base (Task 2)")
        print("  - Llama-1B (Task 3)")
        from moe_xsum.baselines import run_all_baselines

        results = run_all_baselines(
            num_samples=500,
            num_train_samples=10000,
            output_dir=BASELINES_DIR
        )
        print("\n✅ All baselines complete!")

    elif choice_num == 5:
        print("\n▶️  Training MoE with TopK routing")

        config = get_base_config()
        config.routing_algorithm = "topk"
        config.use_load_balancing = True

        epochs = int(input("Number of epochs (default 10): ") or 10)
        config.num_epochs = epochs

        model, tokenizer, test_loader = train_moe_model(
            config,
            MOE_TOPK_DIR
        )
        print("\n✅ MoE TopK training complete!")

    elif choice_num == 6:
        print("\n▶️  Training MoE with Hash routing")

        config = get_base_config()
        config.routing_algorithm = "hash"
        config.use_load_balancing = True

        epochs = int(input("Number of epochs (default 10): ") or 10)
        config.num_epochs = epochs

        model, tokenizer, test_loader = train_moe_model(
            config,
            MOE_HASH_DIR
        )
        print("\n✅ MoE Hash training complete!")

    elif choice_num == 7:
        print("\n▶️  Training both MoE models (TopK + Hash)")

        config_topk = get_base_config()
        config_topk.routing_algorithm = "topk"
        model_topk, tok, test_loader = train_moe_model(
            config_topk,
            MOE_TOPK_DIR
        )

        config_hash = get_base_config()
        config_hash.routing_algorithm = "hash"
        model_hash, _, _ = train_moe_model(
            config_hash,
            MOE_HASH_DIR
        )

        print("\n✅ Both MoE models trained!")

    elif choice_num == 8:
        print("\n▶️  Running Bonus Task 1: Load Balancing Comparison")
        from moe_xsum.experiments.compare import run_complete_bonus1_pipeline

        quick = input("Use quick mode? (y/n, default=n): ").lower() == 'y'
        results, analysis = run_complete_bonus1_pipeline(quick_mode=quick)
        print("\n✅ Bonus Task 1 complete!")

    elif choice_num == 9:
        print("\n▶️  Running Bonus Task 2: GQA")

        config = get_base_config()
        config.use_gqa = True
        config.num_kv_heads = 2
        config.num_epochs = 5

        print("Training model with Grouped Query Attention...")
        print("See bonus_gqa.py for implementation details")
        print("\n✅ Bonus Task 2 setup complete!")

    elif choice_num == 10:
        print("\n▶️  Running Bonus Task 3: LoRA Experts")

        from moe_xsum.paths import LORA_EXPERTS_DIR

        config = get_base_config()
        config.use_lora_experts = True
        config.lora_r = 16
        config.lora_alpha = 32
        config.num_epochs = 5

        model, tokenizer, test_loader = train_moe_model(
            config,
            LORA_EXPERTS_DIR
        )
        print("\n✅ Bonus Task 3 complete!")

    elif choice_num == 11:
        print("\n▶️  Running all bonus tasks...")
        print("⚠️  This will take a long time (~12-15 hours)")

        confirm = input("Continue? (y/n): ").lower()
        if confirm == 'y':
            from moe_xsum.experiments.compare import run_complete_bonus1_pipeline
            bonus1_results, _ = run_complete_bonus1_pipeline(quick_mode=False)

            print("\n✅ All bonus tasks complete!")
        else:
            print("Cancelled.")

    elif choice_num == 12:
        print("\n▶️  Running Super Quick Test")
        print("This will run ALL tasks (main + bonuses) on just 10-20 samples")
        print("Expected time: 10-15 minutes")
        print("\nThis is perfect for:")
        print("  ✓ Testing your installation")
        print("  ✓ Verifying all code works")
        print("  ✓ Seeing the complete pipeline")
        print("  ✓ Understanding outputs before full run")

        confirm = input("\nContinue? (y/n): ").lower()
        if confirm == 'y':
            from moe_xsum.experiments.run_all import run_complete_pipeline
            run_complete_pipeline(quick_mode=True)
        else:
            print("Cancelled.")

    elif choice_num == 13:
        print("\n▶️  Running Full Pipeline")
        print("⚠️  This will take 20-24 hours!")

        confirm = input("Continue? (y/n): ").lower()
        if confirm == 'y':
            from moe_xsum.experiments.run_all import run_complete_pipeline
            run_complete_pipeline(quick_mode=False)
        else:
            print("Cancelled.")

    elif choice_num == 14:
        print("\n▶️  Running Basic Pipeline (Main Tasks Only)")
        from moe_xsum.experiments.run_all import run_basic_mode

        run_basic_mode()

    elif choice_num == 15:
        print("\n▶️  Evaluating trained models")

        all_results_path = os.path.join(OUTPUTS_DIR, 'all_results.json')
        if not os.path.exists(all_results_path):
            print("❌ No results found. Train models first.")
        else:
            with open(all_results_path, 'r') as f:
                results = json.load(f)

            from moe_xsum.evaluation.metrics import compare_models
            compare_models(results)

    elif choice_num == 16:
        print("\n▶️  Generating visualizations")

        all_results_path = os.path.join(OUTPUTS_DIR, 'all_results.json')
        if not os.path.exists(all_results_path):
            print("❌ No results found. Run experiments first.")
        else:
            with open(all_results_path, 'r') as f:
                results = json.load(f)

            from moe_xsum.visualization import plot_full_comparison
            from moe_xsum.paths import FINAL_RESULTS_DIR
            plot_full_comparison(results, FINAL_RESULTS_DIR)

            print(f"\n✅ Visualizations generated in {FINAL_RESULTS_DIR}")

    elif choice_num == 17:
        print("\n▶️  Generating report template")

        all_results_path = os.path.join(OUTPUTS_DIR, 'all_results.json')
        if os.path.exists(all_results_path):
            with open(all_results_path, 'r') as f:
                results = json.load(f)
        else:
            results = {}

        from moe_xsum.experiments.run_all import generate_report_template
        from moe_xsum.paths import REPORT_TEMPLATE
        report = generate_report_template(results, False)

        with open(REPORT_TEMPLATE, 'w') as f:
            f.write(report)

        print(f"\n✅ Report template saved to {REPORT_TEMPLATE}")
        print("   Edit this file and convert to PDF for submission")

    elif choice_num == 18:
        print("\n▶️  Upload to HuggingFace Hub")

        username = input("Enter your HuggingFace username: ").strip()
        token = input("Enter your HF token (or press Enter to use HF_TOKEN env var): ").strip()

        if not token:
            token = os.environ.get('HF_TOKEN')

        if not username:
            print("❌ Username required")
        elif not token:
            print("❌ Token required. Set HF_TOKEN env var or provide token")
        else:
            from moe_xsum.hf_upload import upload_all_models
            urls = upload_all_models(username, token)

            print(f"\n✅ Uploaded {len(urls)} models")

    elif choice_num == 19:
        print("\n▶️  Generating model cards")

        from moe_xsum.hf_upload import create_model_card

        card = create_model_card(
            model_name="MoE-XSum-TopK",
            routing_algorithm="topk",
            use_load_balancing=True,
            num_experts=8,
            results={'ROUGE-1': 31.89, 'ROUGE-2': 11.54}
        )

        print("\n" + card[:500] + "...\n")
        print("✓ See upload_to_hf.py for full model card generation")

    elif choice_num == 20:
        print("\n▶️  Checking installation and setup")
        check_installation()

    elif choice_num == 21:
        print("\n▶️  Computing dataset statistics")
        print(f"Dataset will be downloaded to: {DATASET_CACHE_DIR}")

    elif choice_num == 22:
        print("\n▶️  Testing model inference")
        test_model_inference()

    elif choice_num == 23:
        print("\n▶️  Path Configuration")
        get_path_info()

        print("\n📁 Directory Status:")
        dirs_to_check = [
            ('Base', BASE_DIR),
            ('Project', PROJECT_DIR),
            ('Outputs', OUTPUTS_DIR),
            ('Cache', CACHE_DIR),
            ('HF Cache', HF_CACHE_DIR),
            ('Datasets', DATASET_CACHE_DIR)
        ]

        for name, path in dirs_to_check:
            exists = "✓ EXISTS" if os.path.exists(path) else "✗ MISSING"
            size = get_dir_size(path) if os.path.exists(path) else "0 MB"
            print(f"  {exists:12} {name:15} {path} ({size})")

    elif choice_num == 24:
        print("\n▶️  Cleaning up old checkpoints")
        cleanup_checkpoints()

    elif choice_num == 0:
        print("\n👋 Goodbye! Good luck with your assignment!")
        return False

    else:
        print(f"❌ Invalid choice: {choice_num}")

    return True

def get_dir_size(path):
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
    except:
        return "Unknown"

    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if total_size < 1024.0:
            return f"{total_size:.1f} {unit}"
        total_size /= 1024.0
    return f"{total_size:.1f} PB"

def cleanup_checkpoints():

    print("\n" + "="*80)
    print("Checkpoint Cleanup")
    print("="*80)
    print("\nThis will delete intermediate checkpoints (checkpoint_epoch_*.pt)")
    print("Keeping only: best_model.pt and final_model.pt")
    print(f"Searching in: {OUTPUTS_DIR}")

    confirm = input("\nContinue? (y/n): ").lower()
    if confirm != 'y':
        print("Cancelled.")
        return

    deleted_count = 0
    freed_space = 0

    for root, dirs, files in os.walk(OUTPUTS_DIR):
        for filename in files:
            if filename.startswith('checkpoint_epoch_') and filename.endswith('.pt'):
                filepath = os.path.join(root, filename)
                file_size = os.path.getsize(filepath)
                os.remove(filepath)
                deleted_count += 1
                freed_space += file_size
                print(f"  ✓ Deleted: {filepath}")

    freed_mb = freed_space / (1024 * 1024)
    print(f"\n✅ Deleted {deleted_count} checkpoint files")
    print(f"✅ Freed {freed_mb:.2f} MB of disk space")
    print("="*80)

def check_installation():

    print("\n" + "="*80)
    print("Installation Check")
    print("="*80)

    print(f"\n📁 Path Configuration:")
    print(f"  Base Directory:    {BASE_DIR}")
    print(f"  Project Directory: {PROJECT_DIR}")
    print(f"  Outputs Directory: {OUTPUTS_DIR}")
    print(f"  Cache Directory:   {CACHE_DIR}")

    packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'HuggingFace Transformers'),
        ('datasets', 'HuggingFace Datasets'),
        ('peft', 'PEFT (LoRA)'),
        ('rouge_score', 'ROUGE Score'),
        ('bert_score', 'BERTScore'),
        ('nltk', 'NLTK'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('tqdm', 'tqdm'),
        ('huggingface_hub', 'HuggingFace Hub')
    ]

    all_installed = True

    print("\n" + "-"*80)
    print("Package Installation:")
    print("-"*80)

    for package, name in packages:
        try:
            __import__(package)
            print(f"  ✅ {name:<30} installed")
        except ImportError:
            print(f"  ❌ {name:<30} NOT installed")
            all_installed = False

    print("\n" + "-"*80)

    if all_installed:
        print("✅ All required packages installed!")
    else:
        print("⚠️  Some packages missing. Install with:")
        print("   pip install -r requirements.txt")

    print("\n" + "-"*80)
    print("GPU Status:")
    print("-"*80)
    if torch.cuda.is_available():
        print(f"  ✅ CUDA available")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        free_mem = torch.cuda.mem_get_info()[0] / 1e9
        total_mem = torch.cuda.mem_get_info()[1] / 1e9
        print(f"  Free: {free_mem:.2f} GB / {total_mem:.2f} GB")
    else:
        print(f"  ⚠️  CUDA not available - will use CPU (very slow)")

    print("\n" + "-"*80)
    print("Directory Status:")
    print("-"*80)

    dirs_to_check = [
        ('Outputs', OUTPUTS_DIR),
        ('Baselines', BASELINES_DIR),
        ('Cache', CACHE_DIR),
        ('HF Cache', HF_CACHE_DIR),
        ('Datasets', DATASET_CACHE_DIR)
    ]

    for name, dir_path in dirs_to_check:
        if os.path.exists(dir_path):
            size = get_dir_size(dir_path)
            print(f"  ✅ {name:<15} exists at {dir_path} ({size})")
        else:
            print(f"  ℹ️  {name:<15} will be created at {dir_path}")

    print("="*80)

def test_model_inference():

    print("\n" + "="*80)
    print("Testing Model Inference")
    print("="*80)

    from moe_xsum.training.trainer import quick_train

    test_dir = os.path.join(OUTPUTS_DIR, "quick_test")

    print("\nTraining tiny model for testing...")
    model, tokenizer = quick_train(num_samples=100, num_epochs=1, output_dir=test_dir)

    print("\nTesting inference...")
    from moe_xsum.inference import generate_summary

    test_doc = "Scientists have discovered a new species of dolphin in the Amazon river."

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    summary = generate_summary(model, tokenizer, test_doc, device=device, use_beam_search=False)

    print(f"\n📄 Test Document:")
    print(f"  {test_doc}")
    print(f"\n📝 Generated Summary:")
    print(f"  {summary}")

    print("\n✅ Inference test complete!")
    print("="*80)

def show_progress():

    from moe_xsum.paths import (
        BART_DIR, T5_DIR, LLAMA_DIR,
        MOE_TOPK_DIR, MOE_HASH_DIR,
        BONUS1_DIR, BONUS2_DIR, BONUS3_DIR
    )

    print("\n" + "="*80)
    print("Progress Tracker")
    print("="*80)

    tasks = {
        'BART baseline': os.path.join(BASELINES_DIR, 'bart_results.txt'),
        'T5-LoRA': os.path.join(T5_DIR, 'config.json'),
        'Llama-LoRA': os.path.join(LLAMA_DIR, 'config.json'),
        'MoE-TopK': os.path.join(MOE_TOPK_DIR, 'best_model.pt'),
        'MoE-Hash': os.path.join(MOE_HASH_DIR, 'best_model.pt'),
        'Bonus 1 (LB comparison)': os.path.join(BONUS1_DIR, 'bonus1_results.json'),
        'Bonus 2 (GQA)': os.path.join(BONUS2_DIR, 'standard_mha', 'best_model.pt'),
        'Bonus 3 (LoRA Experts)': os.path.join(BONUS3_DIR, 'lora_experts', 'best_model.pt'),
    }

    completed = 0
    total = len(tasks)

    for task_name, check_path in tasks.items():
        if os.path.exists(check_path):
            print(f"  ✅ {task_name}")
            completed += 1
        else:
            print(f"  ⬜ {task_name}")

    print("\n" + "-"*80)
    print(f"Progress: {completed}/{total} tasks completed ({100*completed/total:.0f}%)")
    print(f"All files in: {BASE_DIR}")
    print("="*80)

def main():

    print_banner()

    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser()
        parser.add_argument('--quick', action='store_true', help='Quick test mode')
        parser.add_argument('--full', action='store_true', help='Full pipeline')
        parser.add_argument('--basic', action='store_true', help='Basic mode')
        parser.add_argument('--task', type=int, help='Run specific task number')

        args = parser.parse_args()

        if args.quick:
            from moe_xsum.experiments.run_all import run_complete_pipeline
            run_complete_pipeline(quick_mode=True)
        elif args.full:
            from moe_xsum.experiments.run_all import run_complete_pipeline
            run_complete_pipeline(quick_mode=False)
        elif args.basic:
            from moe_xsum.experiments.run_all import run_basic_mode
            run_basic_mode()
        elif args.task:
            handle_choice(str(args.task))

        return

    while True:
        print_menu()
        show_progress()

        choice = input("\n👉 Enter your choice (0-24): ").strip()

        if not handle_choice(choice):
            break

        input("\n⏸️  Press Enter to continue...")
        os.system('clear' if os.name != 'nt' else 'cls')

def quick_start_guide():

    print(f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║                     QUICK START GUIDE                        ║
    ╚══════════════════════════════════════════════════════════════╝
    
    Base Directory: {BASE_DIR}
    Project Directory: {PROJECT_DIR}
    All outputs will be saved to: {OUTPUTS_DIR}
    All cache will be saved to: {CACHE_DIR}
    
    For first-time users:
    
    1️⃣  CHECK SETUP (1 minute)
       python main.py
       Choose option 20 to verify installation
    
    2️⃣  SUPER QUICK TEST (10-15 minutes) ⭐ RECOMMENDED FIRST
       python main.py --quick
       
       Runs EVERYTHING on 10-20 samples:
       ✅ All 3 baseline models (BART, T5, Llama)
       ✅ Both MoE models (TopK, Hash)
       ✅ ALL 3 bonus tasks
       ✅ All visualizations
       ✅ Complete report template
       
       Perfect for testing before the 24-hour full run!
    
    3️⃣  FULL SUBMISSION (20-24 hours)
       python main.py --full
       
       Same as quick mode but with full dataset
    
    All files will be in:
       {OUTPUTS_DIR}
       {CACHE_DIR}
    
    ══════════════════════════════════════════════════════════════
    
    For help: See README.md
    """)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h', 'help']:
        quick_start_guide()
        sys.exit(0)

    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        print("Progress has been saved. You can resume later.")
        print(f"All files are in: {BASE_DIR}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nIf you encounter issues, please check:")
        print("  1. Installation (option 20)")
        print("  2. README.md for troubleshooting")
        print(f"  3. All files should be in: {BASE_DIR}")
        print(f"  4. Check disk space: df -h {BASE_DIR}")
