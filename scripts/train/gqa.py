# Bonus 2: hybrid BART+MoE with from-scratch grouped-query attention.
import torch
import json
import sys
import os
from datetime import datetime

from moe_xsum.paths import setup_all_directories, BONUS2_DIR, OUTPUTS_DIR

GQA_DIR = os.path.join(BONUS2_DIR, "gqa")
setup_all_directories()
os.makedirs(GQA_DIR, exist_ok=True)

print("="*80)
print("MODEL 10B: BONUS 2 - Grouped Query Attention (GQA - HYBRID)")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Device: CPU")
print(f"Output directory: {GQA_DIR}")
print("="*80)

from moe_xsum.config import MoEConfig
from moe_xsum.models.hybrid_gqa import create_hybrid_gqa_model
from moe_xsum.models.hybrid import MoETrainer
from transformers import BartTokenizer, TrainingArguments, DataCollatorForSeq2Seq, EarlyStoppingCallback
from datasets import load_dataset
from moe_xsum.evaluation.metrics import evaluate_all_metrics, save_evaluation_results
from tqdm import tqdm

quick_mode = '--quick' in sys.argv

if quick_mode:
    print("\n⚡ QUICK MODE (Memory Optimized)")
    config = MoEConfig(
        num_experts=4,
        k_top=2,
        batch_size=2,
        num_epochs=1,
        routing_algorithm="topk",
        use_load_balancing=True,
        use_gqa=True,
        num_kv_heads=2,
        use_subset=True,
        subset_size=100,
        use_mixed_precision=True,
        gradient_accumulation_steps=4
    )
    num_test = 10
else:
    print("\n🔥 FULL MODE (HYBRID APPROACH - FULL TRAINING DATA)")
    config = MoEConfig(
        d_model=768,
        n_heads=12,
        n_layers=4,
        d_ff=3072,
        num_experts=4,
        k_top=2,
        batch_size=4,
        num_epochs=3,
        learning_rate=5e-5,
        warmup_steps=500,
        routing_algorithm="topk",
        use_load_balancing=True,
        use_gqa=True,
        num_kv_heads=4,
        use_mixed_precision=True,
        gradient_accumulation_steps=8
    )
    num_test = None

print(f"\nConfiguration:")
print(f"  Approach: BART (pre-trained) + YOUR MoE + YOUR GQA (from scratch)")
print(f"  Attention: Grouped Query Attention (GQA)")
print(f"    - Q heads: {config.n_heads}")
print(f"    - KV heads: {config.num_kv_heads} ({config.n_heads // config.num_kv_heads}x compression)")
print(f"  Training: {'100 samples' if quick_mode else 'FULL dataset (~204,045 samples)'}")
print(f"  Testing: {num_test if num_test else '11,334 samples (full)'}")
print(f"  Epochs: {config.num_epochs}")
print(f"  Batch: {config.batch_size} × {config.gradient_accumulation_steps} = {config.batch_size * config.gradient_accumulation_steps}")
print(f"  Mixed Precision: {config.use_mixed_precision}")
print("-"*80)

print("\nCreating hybrid BART + MoE + GQA model...")
model = create_hybrid_gqa_model(config, bart_model_name="facebook/bart-base")
tokenizer = BartTokenizer.from_pretrained("facebook/bart-base")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

model.gradient_checkpointing_enable()
print("✓ Gradient checkpointing enabled (trades compute for memory)")

param_counts = model.count_parameters()
print(f"\nParameter Breakdown (with GQA):")
print(f"  Total: {param_counts['total']:,}")
print(f"  From Scratch (YOUR MoE): {param_counts['moe_from_scratch']:,}")
print(f"  Base Model (BART core + GQA): {param_counts['bart_pretrained']:,}")
print(f"  MoE percentage: {100 * param_counts['moe_from_scratch'] / param_counts['total']:.1f}%")

print("\nLoading XSum dataset...")
dataset = load_dataset("EdinburghNLP/xsum")

if config.use_subset:
    dataset['train'] = dataset['train'].select(range(min(config.subset_size, len(dataset['train']))))
    dataset['validation'] = dataset['validation'].select(range(min(50, len(dataset['validation']))))
    print(f"Using subset: {len(dataset['train'])} training samples")
else:
    total_train = len(dataset['train'])
    print(f"Using FULL training set: {total_train} samples")

    val_subset_size = 5000
    dataset['validation'] = dataset['validation'].select(range(min(val_subset_size, len(dataset['validation']))))
    print(f"Using validation subset: {len(dataset['validation'])} samples (for faster evaluation)")

def preprocess_function(examples):

    inputs = tokenizer(
        examples['document'],
        max_length=1024,
        truncation=True,
        padding='max_length'
    )

    targets = tokenizer(
        examples['summary'],
        max_length=128,
        truncation=True,
        padding='max_length'
    )

    inputs['labels'] = targets['input_ids']

    return inputs

print("Preprocessing dataset...")
train_ds = dataset['train'].map(
    preprocess_function,
    batched=True,
    batch_size=1000,
    remove_columns=dataset['train'].column_names
)

val_ds = dataset['validation'].map(
    preprocess_function,
    batched=True,
    batch_size=1000,
    remove_columns=dataset['validation'].column_names
)

print(f"✓ Preprocessed: {len(train_ds)} train, {len(val_ds)} val")

training_args = TrainingArguments(
    output_dir=GQA_DIR,
    num_train_epochs=config.num_epochs,
    per_device_train_batch_size=config.batch_size,
    per_device_eval_batch_size=config.batch_size,
    gradient_accumulation_steps=config.gradient_accumulation_steps,
    learning_rate=config.learning_rate,
    weight_decay=config.weight_decay,
    warmup_steps=config.warmup_steps,
    logging_steps=200,
    eval_steps=1000,
    save_steps=2000,
    eval_strategy="steps",
    save_strategy="steps",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=False,
    bf16=torch.cuda.is_available() and config.use_mixed_precision,
    save_total_limit=1,
    report_to="none",
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

early_stopping = EarlyStoppingCallback(early_stopping_patience=3)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = MoETrainer(
    moe_config=config,
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=data_collator,
    tokenizer=tokenizer,
    callbacks=[early_stopping]
)

print("\nStarting training on FULL dataset (hybrid approach with GQA - fast convergence)...")
print(f"Total training samples: {len(train_ds)}")
print(f"Effective batch size: {config.batch_size} × {config.gradient_accumulation_steps} = {config.batch_size * config.gradient_accumulation_steps}")
print(f"Memory optimizations: gradient checkpointing + {'bf16' if training_args.bf16 else 'fp32'}")
print(f"Estimated steps per epoch: {len(train_ds) // (config.batch_size * config.gradient_accumulation_steps)}")
print(f"Total training steps: ~{(len(train_ds) // (config.batch_size * config.gradient_accumulation_steps)) * config.num_epochs}")
trainer.train()

print(f"\nSaving to {GQA_DIR}...")
model.save_pretrained(GQA_DIR)
tokenizer.save_pretrained(GQA_DIR)

torch.save({
    'moe_config': config.to_dict(),
    'encoder_moe_state': model.model.encoder.moe_layers.state_dict(),
    'decoder_moe_state': model.model.decoder.moe_layers.state_dict(),
}, os.path.join(GQA_DIR, 'moe_layers.pt'))

print(f"\nGenerating summaries on FULL test set...")
test_dataset = load_dataset("EdinburghNLP/xsum", split='test')

if num_test:
    test_dataset = test_dataset.select(range(num_test))
    print(f"Quick mode: Testing on {num_test} samples")
else:
    print(f"Full mode: Testing on all {len(test_dataset)} samples")

model.eval()
predictions = []
references = []
sources = []

batch_size = 8

for i in tqdm(range(0, len(test_dataset), batch_size), desc="Generating"):
    end_idx = min(i + batch_size, len(test_dataset))
    batch = test_dataset[i:end_idx]

    docs = batch['document'] if isinstance(batch['document'], list) else [batch['document']]
    refs = batch['summary'] if isinstance(batch['summary'], list) else [batch['summary']]

    inputs = tokenizer(
        docs,
        max_length=1024,
        truncation=True,
        padding=True,
        return_tensors='pt'
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_length=128,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
            use_cache=False
        )

    summaries = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    predictions.extend(summaries)
    references.extend(refs)
    sources.extend(docs)

print(f"✓ Generated {len(predictions)} summaries")

print("\nEvaluating GQA model (hybrid)...")
metrics = evaluate_all_metrics(predictions, references, sources)

save_evaluation_results(
    metrics, predictions, references, sources,
    GQA_DIR, 'MoE-GQA'
)

with open(os.path.join(OUTPUTS_DIR, 'model_10b_gqa.json'), 'w') as f:
    json.dump({'MoE-GQA': metrics}, f, indent=2)

print("\n" + "="*80)
print("✅ MODEL 10B COMPLETE: GQA (Hybrid - FULL DATASET)")
print("="*80)
print(f"Approach: BART (pre-trained) + YOUR MoE + YOUR GQA (from scratch)")
print(f"Trained on: {len(train_ds)} samples (100% of full dataset)")
print(f"Evaluated on: {len(predictions)} samples (full test set)")
print(f"Model: {config.d_model}d (BART), {config.n_layers}L, {config.num_experts}E, {config.num_epochs} epochs")
print(f"GQA: {config.n_heads} Q heads, {config.num_kv_heads} KV heads ({config.n_heads // config.num_kv_heads}x compression)")
print(f"ROUGE-1: {metrics['ROUGE-1']:.2f}")
print(f"ROUGE-2: {metrics['ROUGE-2']:.2f}")
print(f"ROUGE-L: {metrics['ROUGE-L']:.2f}")
print(f"BERTScore: {metrics['BERTScore-F1']:.4f}")
print(f"\nResults saved to: {OUTPUTS_DIR}/model_10b_gqa.json")
print(f"Model saved to: {GQA_DIR}/")
print(f"\n📊 BONUS 2 Comparison:")
print(f"  Compare against Model 10 (Standard MHA): model_10_standard_mha.json")
print(f"  Analyze the impact of GQA on:")
print(f"    - Parameter count and memory usage")
print(f"    - Inference speed")
print(f"    - Model quality (ROUGE scores)")
print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
