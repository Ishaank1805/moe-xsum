# Download and cache the XSum dataset (importable).
import os
import pandas as pd
from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download
import json

print("="*80)
print("XSum Dataset Setup (Using Parquet Files)")
print("="*80)

output_path = "./xsum_dataset"

print("\n1. Downloading parquet files from HuggingFace Hub...")

files_to_download = {
    'train': 'data/train-00000-of-00001.parquet',
    'validation': 'data/validation-00000-of-00001.parquet',
    'test': 'data/test-00000-of-00001.parquet'
}

datasets_dict = {}

for split, filename in files_to_download.items():
    print(f"\n  Downloading {split} split...")

    try:
        parquet_path = hf_hub_download(
            repo_id="EdinburghNLP/xsum",
            filename=filename,
            repo_type="dataset"
        )

        print(f"  ✓ Downloaded to: {parquet_path}")

        print(f"  Loading parquet into memory...")
        df = pd.read_parquet(parquet_path)

        dataset = Dataset.from_pandas(df)
        datasets_dict[split] = dataset

        print(f"  ✓ {split}: {len(dataset)} samples")

    except Exception as e:
        print(f"  ❌ Error: {e}")
        raise

print("\n2. Creating DatasetDict...")
full_dataset = DatasetDict(datasets_dict)

print(f"  Train: {len(full_dataset['train'])} samples")
print(f"  Validation: {len(full_dataset['validation'])} samples")
print(f"  Test: {len(full_dataset['test'])} samples")

print(f"\n3. Saving to {output_path}...")

if os.path.exists(output_path):
    import shutil
    shutil.rmtree(output_path)

full_dataset.save_to_disk(output_path)

print(f"✓ Saved successfully")

print("\n4. Verifying...")
from datasets import load_from_disk

loaded = load_from_disk(output_path)

print(f"  ✓ Train: {len(loaded['train'])} samples")
print(f"  ✓ Validation: {len(loaded['validation'])} samples")
print(f"  ✓ Test: {len(loaded['test'])} samples")

print("\n5. Sample data:")
sample = loaded['test'][0]
print(f"  Columns: {list(sample.keys())}")
print(f"  Document (first 100 chars): {sample['document'][:100]}...")
print(f"  Summary: {sample['summary']}")

print("\n" + "="*80)
print("✅ Setup Complete!")
print("="*80)
print(f"\nDataset saved to: {output_path}")
print("\nNext step:")
print("  python main.py --quick")
print("="*80)
