# BART inference and PEFT fine-tuning of T5/Llama baselines.
import torch
import os
import gc
from typing import List, Tuple, Optional, Dict
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel, prepare_model_for_kbit_training
from datasets import load_dataset
from tqdm import tqdm

def run_bart_inference(num_samples: Optional[int] = None,
                      output_file: str = './outputs/baselines/bart_results.txt') -> Tuple[List[str], List[str], List[str]]:

    print("="*80)
    print("TASK 1: BART Baseline Inference (OPTIMIZED)")
    print("="*80)

    print("\nLoading facebook/bart-large-xsum...")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-xsum")
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-xsum")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    print(f"Model loaded on {device}")

    print("Loading XSum test set...")
    test_dataset = load_dataset("EdinburghNLP/xsum", split='test')

    if num_samples:
        test_dataset = test_dataset.select(range(min(num_samples, len(test_dataset))))
        print(f"Using {len(test_dataset)} samples")
    else:
        print(f"Using full test set: {len(test_dataset)} samples")

    print("\nGenerating summaries (batched for speed)...")

    predictions = []
    references = []
    sources = []

    batch_size = 8

    for i in tqdm(range(0, len(test_dataset), batch_size), desc="BART Inference"):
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
            summary_ids = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=62,
                num_beams=6,
                length_penalty=1.0,
                early_stopping=True,
                no_repeat_ngram_size=3
            )

        summaries = tokenizer.batch_decode(summary_ids, skip_special_tokens=True)

        predictions.extend(summaries)
        references.extend(refs)
        sources.extend(docs)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("BART Baseline Results\n")
        f.write("="*80 + "\n\n")

        for i, (pred, ref, src) in enumerate(zip(predictions[:100], references[:100], sources[:100])):
            f.write(f"Example {i+1}\n")
            f.write("-"*80 + "\n")
            f.write(f"DOCUMENT: {src[:150]}...\n\n")
            f.write(f"REFERENCE: {ref}\n\n")
            f.write(f"PREDICTED: {pred}\n\n")
            f.write("="*80 + "\n\n")

    print(f"\n✓ BART inference complete!")
    print(f"✓ Results saved to {output_file}")

    return predictions, references, sources

def finetune_t5_lora(model_name: str = "google-t5/t5-base",
                    output_dir: str = './outputs/baselines/t5_lora',
                    num_train_samples: Optional[int] = None,
                    num_epochs: int = 3) -> Tuple[object, object]:

    print("="*80)
    print("TASK 2: Fine-tuning T5-BASE with LoRA (SPEED OPTIMIZED)")
    print("="*80)

    print(f"\nLoading {model_name}...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    original_params = sum(p.numel() for p in model.parameters())
    print(f"Original model parameters: {original_params:,}")

    print("\nConfiguring LoRA (optimized)...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=["q", "v"],
        lora_dropout=0.05,
        bias="none",
        inference_mode=False
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("\nLoading XSum dataset...")
    dataset = load_dataset("EdinburghNLP/xsum")

    if num_train_samples:
        dataset['train'] = dataset['train'].select(range(min(num_train_samples, len(dataset['train']))))
        dataset['validation'] = dataset['validation'].select(range(min(5000, len(dataset['validation']))))
        print(f"Using {len(dataset['train'])} training samples")
    else:
        print(f"Using full training set: {len(dataset['train'])} samples")
        dataset['validation'] = dataset['validation'].select(range(5000))

    def preprocess_function(examples):
        inputs = tokenizer(
            examples['document'],
            max_length=400,
            truncation=True,
            padding='max_length'
        )

        targets = tokenizer(
            examples['summary'],
            max_length=90,
            truncation=True,
            padding='max_length'
        )

        inputs['labels'] = targets['input_ids']
        return inputs

    print("Preprocessing dataset...")
    train_dataset = dataset['train'].map(
        preprocess_function,
        batched=True,
        batch_size=1000,
        remove_columns=dataset['train'].column_names
    )

    val_dataset = dataset['validation'].map(
        preprocess_function,
        batched=True,
        batch_size=1000,
        remove_columns=dataset['validation'].column_names
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=1e-3,
        weight_decay=0.01,
        warmup_steps=300,
        logging_steps=200,
        eval_steps=1000,
        save_steps=2000,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=torch.cuda.is_available(),
        save_total_limit=1,
        report_to="none",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=3,
        early_stopping_threshold=0.0
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[early_stopping]
    )

    print("\nStarting training with early stopping...")
    print(f"Effective batch size: 16 × 2 = 32")
    trainer.train()

    print(f"\nSaving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n✓ T5-base fine-tuning complete!")
    print("💡 Optimizations: Early stopping, mixed precision, larger batches")

    return model, tokenizer

def instruction_tune_llama(model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
                          output_dir: str = './outputs/baselines/llama_lora',
                          num_train_samples: Optional[int] = None,
                          num_epochs: int = 3) -> Tuple[object, object]:

    print("="*80)
    print("TASK 3: Llama 1B with 4-bit LoRA (SPEED OPTIMIZED)")
    print("="*80)

    torch.cuda.empty_cache()
    gc.collect()

    if torch.cuda.is_available():
        free_mem = torch.cuda.mem_get_info()[0] / 1e9
        total_mem = torch.cuda.mem_get_info()[1] / 1e9
        print(f"\nGPU Memory: {free_mem:.2f} GB free / {total_mem:.2f} GB total")

    print(f"\nLoading {model_name} with 4-bit quantization...")
    print("Note: Requires HuggingFace authentication")

    try:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

        model.gradient_checkpointing_enable()
        model = prepare_model_for_kbit_training(model)

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = tokenizer.eos_token_id

        print("\nConfiguring LoRA (optimized for speed)...")
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            inference_mode=False
        )

        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        torch.cuda.empty_cache()
        gc.collect()

        print("\nLoading XSum dataset...")
        dataset = load_dataset("EdinburghNLP/xsum")

        if num_train_samples:
            dataset['train'] = dataset['train'].select(range(min(num_train_samples, len(dataset['train']))))
            dataset['validation'] = dataset['validation'].select(range(min(2000, len(dataset['validation']))))
        else:
            dataset['validation'] = dataset['validation'].select(range(5000))

        print(f"Training samples: {len(dataset['train'])}")
        print(f"Validation samples: {len(dataset['validation'])}")

        def format_instruction(examples):
            prompts = []
            for doc, summary in zip(examples['document'], examples['summary']):
                doc_truncated = doc[:400] if len(doc) > 400 else doc

                prompt = f"Summarize in one sentence:\n{doc_truncated}\n\nSummary: {summary}"
                prompts.append(prompt)

            tokenized = tokenizer(
                prompts,
                max_length=350,
                truncation=True,
                padding='max_length'
            )

            tokenized['labels'] = tokenized['input_ids'].copy()
            return tokenized

        print("Formatting for instruction tuning...")
        train_dataset = dataset['train'].map(
            format_instruction,
            batched=True,
            batch_size=500,
            remove_columns=dataset['train'].column_names
        )

        val_dataset = dataset['validation'].map(
            format_instruction,
            batched=True,
            batch_size=500,
            remove_columns=dataset['validation'].column_names
        )

        torch.cuda.empty_cache()
        gc.collect()

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=8,
            learning_rate=3e-4,
            weight_decay=0.01,
            warmup_steps=100,
            logging_steps=100,
            eval_steps=500,
            save_steps=1000,
            eval_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=True,
            bf16=False,
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
            save_total_limit=1,
            report_to="none",
            max_grad_norm=0.3,
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
        )

        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=3
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            callbacks=[early_stopping]
        )

        print("\nStarting training with early stopping...")
        print(f"Effective batch size: 2 × 8 = 16")
        trainer.train()

        print(f"\nSaving to {output_dir}...")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        print("\n✓ Llama tuning complete!")

        return model, tokenizer

    except torch.cuda.OutOfMemoryError as e:
        print(f"\n⚠️ CUDA OOM Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Clear GPU: nvidia-smi | grep python | awk '{print $5}' | xargs -r kill -9")
        print("  2. Reduce num_train_samples")
        print("  3. Increase gradient_accumulation_steps to 16")

        torch.cuda.empty_cache()
        gc.collect()

        return None, None

    except Exception as e:
        print(f"\n⚠️ Warning: Llama model failed: {e}")
        print("Skipping Llama baseline...")

        return None, None

def generate_from_seq2seq(model, tokenizer, num_samples: Optional[int] = None) -> Tuple[List[str], List[str], List[str]]:

    device = next(model.parameters()).device
    model.eval()

    print("Loading test set...")
    test_dataset = load_dataset("EdinburghNLP/xsum", split='test')

    if num_samples:
        test_dataset = test_dataset.select(range(min(num_samples, len(test_dataset))))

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
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors='pt'
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=90,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )

        summaries = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        predictions.extend(summaries)
        references.extend(refs)
        sources.extend(docs)

    return predictions, references, sources

def generate_from_causal_lm(model, tokenizer, num_samples: Optional[int] = None) -> Tuple[List[str], List[str], List[str]]:

    device = next(model.parameters()).device
    model.eval()

    print("Loading test set...")
    test_dataset = load_dataset("EdinburghNLP/xsum", split='test')

    if num_samples:
        test_dataset = test_dataset.select(range(min(num_samples, len(test_dataset))))

    predictions = []
    references = []
    sources = []

    batch_size = 4

    for i in tqdm(range(0, len(test_dataset), batch_size), desc="Generating"):
        end_idx = min(i + batch_size, len(test_dataset))
        batch = test_dataset[i:end_idx]

        docs = batch['document'] if isinstance(batch['document'], list) else [batch['document']]
        refs = batch['summary'] if isinstance(batch['summary'], list) else [batch['summary']]

        prompts = [f"Summarize in one sentence:\n{doc[:400]}\n\nSummary: " for doc in docs]

        inputs = tokenizer(prompts, max_length=450, truncation=True, padding=True, return_tensors='pt').to(device)
        input_length = inputs['input_ids'].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=90,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        for output in output_ids:
            generated_ids = output[input_length:]
            summary = tokenizer.decode(generated_ids, skip_special_tokens=True).split('\n')[0].strip()
            predictions.append(summary)

        references.extend(refs)
        sources.extend(docs)

    return predictions, references, sources

def run_all_baselines(num_samples: Optional[int] = 1000,
                     num_train_samples: Optional[int] = None,
                     output_dir: str = './outputs/baselines') -> Dict:

    os.makedirs(output_dir, exist_ok=True)

    results = {}

    print("\n" + "="*80)
    print("Task 1: BART Baseline")
    print("="*80)

    bart_preds, bart_refs, bart_srcs = run_bart_inference(num_samples)
    results['BART'] = {
        'predictions': bart_preds,
        'references': bart_refs,
        'sources': bart_srcs
    }

    torch.cuda.empty_cache()

    print("\n" + "="*80)
    print("Task 2: T5-base with LoRA (optimized)")
    print("="*80)

    t5_model, t5_tokenizer = finetune_t5_lora(
        model_name="google-t5/t5-base",
        output_dir=os.path.join(output_dir, 't5_lora'),
        num_train_samples=num_train_samples,
        num_epochs=3
    )

    print("\nGenerating with T5-base...")
    t5_preds, t5_refs, t5_srcs = generate_from_seq2seq(t5_model, t5_tokenizer, num_samples)
    results['T5-LoRA'] = {
        'predictions': t5_preds,
        'references': t5_refs,
        'sources': t5_srcs
    }

    del t5_model
    torch.cuda.empty_cache()

    print("\n" + "="*80)
    print("Task 3: Llama 1B with 4-bit LoRA")
    print("="*80)

    llama_model, llama_tokenizer = instruction_tune_llama(
        output_dir=os.path.join(output_dir, 'llama_lora'),
        num_train_samples=num_train_samples,
        num_epochs=3
    )

    if llama_model is not None and llama_tokenizer is not None:
        print("\nGenerating with Llama...")
        llama_preds, llama_refs, llama_srcs = generate_from_causal_lm(llama_model, llama_tokenizer, num_samples)
        results['Llama-1B-LoRA'] = {
            'predictions': llama_preds,
            'references': llama_refs,
            'sources': llama_srcs
        }
    else:
        print("\n⚠️ Skipping Llama evaluation (model failed to load)")
        print("Continuing with BART and T5 baselines only...")

    print("\n✅ All baselines complete!")
    print(f"✅ Successfully trained {len(results)} baseline models")

    return results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['bart', 't5', 'llama', 'all'], default='bart')
    parser.add_argument('--samples', type=int, default=100)

    args = parser.parse_args()

    if args.task == 'bart':
        preds, refs, srcs = run_bart_inference(args.samples)
        from moe_xsum.evaluation.metrics import compute_rouge
        results = compute_rouge(preds, refs)
        print(f"\nROUGE-1: {results['ROUGE-1']:.2f}")

    elif args.task == 't5':
        model, tokenizer = finetune_t5_lora(num_train_samples=1000, num_epochs=1)
        preds, refs, srcs = generate_from_seq2seq(model, tokenizer, 50)
        from moe_xsum.evaluation.metrics import compute_rouge
        results = compute_rouge(preds, refs)
        print(f"\nROUGE-1: {results['ROUGE-1']:.2f}")

    elif args.task == 'llama':
        model, tokenizer = instruction_tune_llama(num_train_samples=1000, num_epochs=1)
        if model is not None:
            preds, refs, srcs = generate_from_causal_lm(model, tokenizer, 50)
            from moe_xsum.evaluation.metrics import compute_rouge
            results = compute_rouge(preds, refs)
            print(f"\nROUGE-1: {results['ROUGE-1']:.2f}")

    elif args.task == 'all':
        all_results = run_all_baselines(args.samples, args.samples * 10)
        print(f"\n✓ Trained {len(all_results)} models")
        for name in all_results.keys():
            print(f"  - {name}")
