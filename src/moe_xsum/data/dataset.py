# XSum loading, tokenization and PyTorch dataloaders.
import torch
import os
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Optional, Tuple
from tqdm import tqdm
import numpy as np

class XSumDataset(Dataset):

    def __init__(self, split: str = 'train', tokenizer=None,
                 max_src_len: int = 400, max_tgt_len: int = 90,
                 use_subset: bool = False, subset_size: int = 1000):

        print(f"Loading XSum {split} dataset...")

        self.dataset = load_dataset("EdinburghNLP/xsum", split=split)

        if use_subset:
            max_idx = min(subset_size, len(self.dataset))
            self.dataset = self.dataset.select(range(max_idx))
            print(f"Using subset: {len(self.dataset)} samples")
        else:
            print(f"Loaded {len(self.dataset)} samples")

        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]

        src_encoded = self.tokenizer(
            example['document'],
            max_length=self.max_src_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )

        tgt_encoded = self.tokenizer(
            example['summary'],
            max_length=self.max_tgt_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'input_ids': src_encoded['input_ids'].squeeze(0),
            'attention_mask': src_encoded['attention_mask'].squeeze(0),
            'labels': tgt_encoded['input_ids'].squeeze(0),
            'document': example['document'],
            'summary': example['summary']
        }

def prepare_dataloaders(config, tokenizer_name: str = "facebook/bart-base",
                       num_workers: int = 2) -> Tuple:

    print("\n" + "="*80)
    print("Preparing Data Loaders")
    print("="*80)

    print(f"Loading tokenizer: {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    train_dataset = XSumDataset(
        'train', tokenizer,
        config.max_seq_length, config.max_summary_length,
        config.use_subset, config.subset_size
    )

    val_dataset = XSumDataset(
        'validation', tokenizer,
        config.max_seq_length, config.max_summary_length,
        config.use_subset, config.subset_size // 10 if config.use_subset else 0
    )

    test_dataset = XSumDataset(
        'test', tokenizer,
        config.max_seq_length, config.max_summary_length,
        False, 0
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"\nDataLoaders ready:")
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val:   {len(val_loader)} batches")
    print(f"  Test:  {len(test_loader)} batches")
    print("="*80)

    return train_loader, val_loader, test_loader, tokenizer

def check_dataset_exists():
    if not os.path.exists(DATASET_PATH):
        print("\n❌ Dataset not found!")
        print("Please run: python setup_dataset.py")
        return False
    return True

if __name__ == "__main__":
    print("Testing data utilities...")

    from moe_xsum.config import MoEConfig
    config = MoEConfig(batch_size=4, use_subset=True, subset_size=100)

    train_loader, val_loader, test_loader, tokenizer = prepare_dataloaders(config)

    batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  input_ids: {batch['input_ids'].shape}")
    print(f"  labels: {batch['labels'].shape}")

    print("\n✅ Data utils working correctly!")
