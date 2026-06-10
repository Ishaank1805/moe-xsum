# Hugging Face upload script for the hash MoE model.
from huggingface_hub import HfApi
import os

model_dir = "./runs/outputs/moe_hash"

hf_repo = "Ishaank18/moe-load-hash-xsum"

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

print(f"\nStep 3: Uploading files from {model_dir}...")
print("Files to upload:")
for file in os.listdir(model_dir):
    if not file.startswith('checkpoint-'):
        size = os.path.getsize(os.path.join(model_dir, file)) / (1024*1024)
        print(f"  - {file} ({size:.1f} MB)")

try:
    api.upload_folder(
        folder_path=model_dir,
        repo_id=hf_repo,
        repo_type="model",
        ignore_patterns=["checkpoint-*"],
    )
    print(f"\n✅ Success! Model available at: https://huggingface.co/{hf_repo}")
except Exception as e:
    print(f"\n❌ Upload failed: {e}")
