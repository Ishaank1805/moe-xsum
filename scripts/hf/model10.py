# Hugging Face upload script for the standard-MHA model.
from huggingface_hub import HfApi
import os

model_dir = "/scratch/atharv.johar/anlp3/outputs/bonus2/standard_mha"

hf_repo = "Ishaank18/moe-standard-mha-xsum"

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

print(f"\nStep 3: Uploading MODEL FILES from {model_dir}...")

files_to_upload = [
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "moe_layers.pt",
]

print("Uploading:")
uploaded = []
for filename in files_to_upload:
    filepath = os.path.join(model_dir, filename)
    if os.path.exists(filepath):
        try:
            api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=filename,
                repo_id=hf_repo,
            )
            size = os.path.getsize(filepath) / (1024*1024)
            print(f"  ✓ {filename} ({size:.1f} MB)")
            uploaded.append(filename)
        except Exception as e:
            print(f"  ✗ {filename} - Error: {e}")
    else:
        print(f"  - {filename} (not found)")

print(f"\n✅ Success! Uploaded {len(uploaded)}/{len(files_to_upload)} files")
print(f"Model available at: https://huggingface.co/{hf_repo}")
print("\n📝 For your report (BONUS 2):")
print(f"   Standard MHA Baseline: https://huggingface.co/{hf_repo}")
print(f"   (Compare with GQA model for BONUS 2 analysis)")
