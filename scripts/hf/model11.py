# Hugging Face upload script for the LoRA-experts model.
from huggingface_hub import HfApi
import os

model_dir = "/scratch/atharv.johar/anlp3/outputs/bonus3/lora_experts"

hf_repo = "Ishaank18/moe-lora-experts-xsum"

print("Step 1: Checking authentication...")
api = HfApi()
try:
    user_info = api.whoami()
    print(f"✓ Logged in as: {user_info['name']}")
except Exception as e:
    print(f"❌ Not logged in! Run: huggingface-cli login")
    exit(1)

print(f"\nStep 2: Creating repository {hf_repo}...")
try:
    api.create_repo(hf_repo, repo_type="model", exist_ok=True)
    print("✓ Repository created/exists")
except Exception as e:
    print(f"Error: {e}")
    exit(1)

print(f"\nStep 3: Uploading MODEL FILES ONLY from {model_dir}...")

ignore_patterns = [
    "*predictions.txt",
    "*references.txt",
    "*sources.txt",
    "*metrics.json",
    "*human_eval*",
    "training_history.json",
    "checkpoint-*",
]

print("Uploading:")
print("  ✓ model.safetensors (model weights)")
print("  ✓ moe_layers.pt (YOUR MoE with LoRA architecture)")
print("  ✓ config.json, tokenizer files")
print("\nSkipping:")
for pattern in ignore_patterns:
    print(f"  ✗ {pattern}")

try:
    api.upload_folder(
        folder_path=model_dir,
        repo_id=hf_repo,
        repo_type="model",
        ignore_patterns=ignore_patterns,
    )
    print(f"\n✅ Success! Model available at: https://huggingface.co/{hf_repo}")
    print("\n📝 For your report (BONUS 3):")
    print(f"   LoRA-based MoE Experts: https://huggingface.co/{hf_repo}")
except Exception as e:
    print(f"\n❌ Upload failed: {e}")
