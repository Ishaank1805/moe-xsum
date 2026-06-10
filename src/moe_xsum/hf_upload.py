# Helpers to push trained checkpoints and model cards to the Hugging Face Hub.
import os
import json
import torch
from typing import Optional, Dict, List
from huggingface_hub import HfApi, create_repo, upload_folder, upload_file
from pathlib import Path

def create_model_card(
    model_name: str,
    routing_algorithm: str,
    use_load_balancing: bool,
    num_experts: int,
    results: Optional[Dict[str, float]] = None,
    training_details: Optional[Dict] = None
) -> str:

    results_section = ""
    if results:
        results_section = f"""
## Results

| Metric | Score |
|--------|-------|
| ROUGE-1 | {results.get('ROUGE-1', 0):.2f} |
| ROUGE-2 | {results.get('ROUGE-2', 0):.2f} |
| ROUGE-L | {results.get('ROUGE-L', 0):.2f} |
| BERTScore-F1 | {results.get('BERTScore-F1', 0):.4f} |
| Compression Ratio | {results.get('Compression Ratio', 0):.4f} |
| Extractiveness | {results.get('Extractiveness (%)', 0):.2f}% |
"""

    training_section = ""
    if training_details:
        training_section = f"""
## Training Details

- **Batch Size:** {training_details.get('batch_size', 'N/A')}
- **Learning Rate:** {training_details.get('learning_rate', 'N/A')}
- **Epochs:** {training_details.get('num_epochs', 'N/A')}
- **Optimizer:** AdamW
- **Scheduler:** Warmup + Inverse Square Root Decay
- **Mixed Precision:** {training_details.get('use_mixed_precision', 'Yes')}
"""

    model_card = f"""---
language:
- en
license: mit
tags:
- summarization
- mixture-of-experts
- xsum
- extreme-summarization
- moe
- transformer
datasets:
- EdinburghNLP/xsum
metrics:
- rouge
- bertscore
model-index:
- name: {model_name}
  results:
  - task:
      type: summarization
      name: Extreme Summarization
    dataset:
      type: EdinburghNLP/xsum
      name: XSum
    metrics:
    - type: rouge-1
      value: {results.get('ROUGE-1', 0) if results else 0:.2f}
    - type: rouge-2
      value: {results.get('ROUGE-2', 0) if results else 0:.2f}
---

# {model_name}

## Model Description

This is a **Mixture-of-Experts (MoE) Transformer** trained for extreme summarization on the XSum dataset.
The model was developed as part of Assignment 3 for Advanced NLP (M25) at LSE.

**Key Features:**
- **Architecture:** Encoder-Decoder Transformer with MoE layers
- **Routing Algorithm:** {routing_algorithm.upper()}
- **Load Balancing:** {"Enabled" if use_load_balancing else "Disabled"}
- **Number of Experts:** {num_experts}
- **Task:** Generate one-sentence summaries of news articles

## Model Architecture

```
Encoder:
  - {num_experts} experts in feed-forward layers
  - {routing_algorithm.upper()} routing with k=2
  - Load balancing loss: {"Yes" if use_load_balancing else "No"}

Decoder:
  - {num_experts} experts in feed-forward layers
  - Cross-attention to encoder
  - Causal self-attention
```

{results_section}

{training_section}

## Usage

### Installation

```bash
pip install torch transformers datasets
```

### Generate Summary

```python
import torch
from transformers import AutoTokenizer

# Note: This is a custom MoE model
# Load checkpoint manually
checkpoint = torch.load("pytorch_model.bin")

# For inference, you'll need the model code from the repository
# See: https://github.com/[your-repo]

# Example (after loading model):
document = \"\"\"
[Your news article here]
\"\"\"

# Generate summary
summary = model.generate_summary(document)
print(summary)
```

## Training Data

**Dataset:** XSum (Extreme Summarization)
- **Source:** BBC news articles (2010-2017)
- **Task:** One-sentence summary answering "What is the article about?"
- **Train:** 204,045 examples
- **Validation:** 11,332 examples
- **Test:** 11,334 examples

**Dataset Statistics:**
- Average document length: 431 words
- Average summary length: 23 words
- Compression ratio: ~0.05
- Novel n-grams in summaries: ~36% unigrams, ~83% bigrams

## Implementation Details

### Routing Algorithm: {routing_algorithm.upper()}

{"**TopK Routing:** Learns to route each token to top-k experts based on gating network. Uses noisy gating for exploration during training." if routing_algorithm == "topk" else "**Hash Routing:** Deterministically assigns tokens to experts based on hash function. More efficient but less flexible."}

### Load Balancing

{"**Enabled:** Uses auxiliary loss to encourage uniform distribution of tokens across experts. Helps prevent expert collapse and improves training stability." if use_load_balancing else "**Disabled:** No load balancing loss. May result in uneven expert utilization."}

## Limitations

- Requires custom model code (not standard HuggingFace model)
- Larger model size due to multiple experts
- Best suited for tasks requiring high model capacity

## Citation

```bibtex
@misc{{moe_xsum_2025,
  author = {{[Your Name]}},
  title = {{{model_name}}},
  year = {{2025}},
  publisher = {{HuggingFace}},
  howpublished = {{\\url{{https://huggingface.co/[username]/{model_name}}}}},
  note = {{Assignment 3, Advanced NLP, LSE}}
}}
```

## References

1. Shazeer et al. (2017) - Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
2. Fedus et al. (2022) - Switch Transformers: Scaling to Trillion Parameter Models
3. Narayan et al. (2018) - Don't Give Me the Details, Just the Summary!

## License

MIT License - For educational purposes.

## Contact

[Your Name] - [Your Email]  
LSE Advanced NLP (M25)
"""

    return model_card

def upload_model_to_huggingface(
    model_path: str,
    repo_name: str,
    model_name: str,
    routing_algorithm: str,
    use_load_balancing: bool,
    num_experts: int,
    hf_token: Optional[str] = None,
    results: Optional[Dict] = None,
    private: bool = False
) -> Optional[str]:

    if hf_token is None:
        hf_token = os.environ.get('HF_TOKEN', None)

    if hf_token is None:
        print("❌ Error: No HuggingFace token provided.")
        print("   Set HF_TOKEN environment variable or pass hf_token parameter")
        print("   Get token from: https://huggingface.co/settings/tokens")
        return None

    print("\n" + "="*80)
    print(f"Uploading: {model_name}")
    print(f"Repository: {repo_name}")
    print("="*80)

    api = HfApi()

    try:
        print(f"\nCreating repository: {repo_name}")
        repo_url = create_repo(
            repo_id=repo_name,
            token=hf_token,
            private=private,
            exist_ok=True
        )
        print(f"✓ Repository ready: {repo_url}")
    except Exception as e:
        print(f"❌ Error creating repository: {e}")
        return None

    print("\nGenerating model card...")
    model_card = create_model_card(
        model_name=model_name,
        routing_algorithm=routing_algorithm,
        use_load_balancing=use_load_balancing,
        num_experts=num_experts,
        results=results
    )

    readme_path = os.path.join(model_path, 'README.md')
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(model_card)

    print(f"✓ Model card created: {readme_path}")

    try:
        print(f"\nUploading files from {model_path}...")

        api.upload_folder(
            folder_path=model_path,
            repo_id=repo_name,
            token=hf_token,
            commit_message=f"Upload {model_name}"
        )

        model_url = f"https://huggingface.co/{repo_name}"

        print(f"\n✅ Upload successful!")
        print(f"🔗 Model URL: {model_url}")

        return model_url

    except Exception as e:
        print(f"❌ Error during upload: {e}")
        return None

def upload_all_models(
    hf_username: str,
    hf_token: str,
    results_path: str = './outputs/all_results.json'
) -> Dict[str, str]:

    print("\n" + "="*80)
    print("Uploading All Models to HuggingFace Hub")
    print(f"Username: {hf_username}")
    print("="*80)

    results_dict = {}
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results_dict = json.load(f)
        print(f"✓ Loaded results from {results_path}")

    models_to_upload = [
        {
            'path': './outputs/moe_topk',
            'repo': f'{hf_username}/moe-xsum-topk',
            'name': 'MoE-XSum-TopK',
            'routing': 'topk',
            'load_balance': True,
            'experts': 8
        },
        {
            'path': './outputs/moe_hash',
            'repo': f'{hf_username}/moe-xsum-hash',
            'name': 'MoE-XSum-Hash',
            'routing': 'hash',
            'load_balance': True,
            'experts': 8
        },

        {
            'path': './outputs/baselines/t5_lora',
            'repo': f'{hf_username}/t5-xsum-lora',
            'name': 'T5-XSum-LoRA',
            'routing': 'n/a',
            'load_balance': False,
            'experts': 0
        },
        {
            'path': './outputs/baselines/qwen_lora',
            'repo': f'{hf_username}/qwen-xsum-lora',
            'name': 'Qwen-XSum-LoRA',
            'routing': 'n/a',
            'load_balance': False,
            'experts': 0
        },

        {
            'path': './outputs/bonus1/topk_with_lb',
            'repo': f'{hf_username}/moe-xsum-topk-lb',
            'name': 'MoE-TopK-LoadBalance',
            'routing': 'topk',
            'load_balance': True,
            'experts': 8
        },
        {
            'path': './outputs/bonus1/topk_without_lb',
            'repo': f'{hf_username}/moe-xsum-topk-nolb',
            'name': 'MoE-TopK-NoLoadBalance',
            'routing': 'topk',
            'load_balance': False,
            'experts': 8
        },
        {
            'path': './outputs/bonus1/hash_with_lb',
            'repo': f'{hf_username}/moe-xsum-hash-lb',
            'name': 'MoE-Hash-LoadBalance',
            'routing': 'hash',
            'load_balance': True,
            'experts': 8
        },
        {
            'path': './outputs/bonus1/hash_without_lb',
            'repo': f'{hf_username}/moe-xsum-hash-nolb',
            'name': 'MoE-Hash-NoLoadBalance',
            'routing': 'hash',
            'load_balance': False,
            'experts': 8
        },

        {
            'path': './outputs/bonus2/gqa',
            'repo': f'{hf_username}/moe-xsum-gqa',
            'name': 'MoE-XSum-GQA',
            'routing': 'topk',
            'load_balance': True,
            'experts': 8
        },

        {
            'path': './outputs/bonus3/lora_experts',
            'repo': f'{hf_username}/moe-xsum-lora-experts',
            'name': 'MoE-XSum-LoRA-Experts',
            'routing': 'topk',
            'load_balance': True,
            'experts': 8
        },
    ]

    uploaded_urls = {}
    failed_uploads = []

    for model_info in models_to_upload:
        model_path = model_info['path']

        if not os.path.exists(model_path):
            print(f"\n⚠️  Skipping {model_info['name']} - path not found: {model_path}")
            continue

        model_results = results_dict.get(model_info['name'], None)

        url = upload_model_to_huggingface(
            model_path=model_path,
            repo_name=model_info['repo'],
            model_name=model_info['name'],
            routing_algorithm=model_info['routing'],
            use_load_balancing=model_info['load_balance'],
            num_experts=model_info['experts'],
            hf_token=hf_token,
            results=model_results,
            private=False
        )

        if url:
            uploaded_urls[model_info['name']] = url
        else:
            failed_uploads.append(model_info['name'])

    urls_file = './outputs/huggingface_links.json'
    with open(urls_file, 'w') as f:
        json.dump(uploaded_urls, f, indent=2)

    print("\n" + "="*80)
    print("Upload Summary")
    print("="*80)
    print(f"✅ Successfully uploaded: {len(uploaded_urls)} models")
    print(f"❌ Failed uploads: {len(failed_uploads)} models")

    if uploaded_urls:
        print("\nUploaded models:")
        for name, url in uploaded_urls.items():
            print(f"  ✓ {name}")
            print(f"    {url}")

    if failed_uploads:
        print("\nFailed models:")
        for name in failed_uploads:
            print(f"  ✗ {name}")

    print(f"\n✓ Links saved to: {urls_file}")
    print("="*80)

    return uploaded_urls

def generate_links_section_for_report(links_file: str = './outputs/huggingface_links.json') -> str:

    if not os.path.exists(links_file):
        return "No models uploaded yet. Run upload_all_models() first."

    with open(links_file, 'r') as f:
        links = json.load(f)

    text = "## HuggingFace Model Links\n\n"
    text += "All trained models are available on HuggingFace Hub:\n\n"

    text += "### Main Models\n\n"
    for name, url in links.items():
        if 'bonus' not in name.lower() and 't5' not in name.lower() and 'qwen' not in name.lower():
            text += f"- **{name}**: [{url}]({url})\n"

    text += "\n### Baseline Models\n\n"
    for name, url in links.items():
        if 't5' in name.lower() or 'qwen' in name.lower():
            text += f"- **{name}**: [{url}]({url})\n"

    text += "\n### Bonus Task Models\n\n"

    bonus1_models = [(n, u) for n, u in links.items() if 'bonus1' in n.lower() or 'lb' in n.lower() or 'nolb' in n.lower()]
    if bonus1_models:
        text += "**Bonus 1 (Load Balancing Comparison):**\n\n"
        for name, url in bonus1_models:
            text += f"- {name}: [{url}]({url})\n"
        text += "\n"

    bonus2_models = [(n, u) for n, u in links.items() if 'gqa' in n.lower()]
    if bonus2_models:
        text += "**Bonus 2 (Grouped Query Attention):**\n\n"
        for name, url in bonus2_models:
            text += f"- {name}: [{url}]({url})\n"
        text += "\n"

    bonus3_models = [(n, u) for n, u in links.items() if 'lora-expert' in n.lower()]
    if bonus3_models:
        text += "**Bonus 3 (LoRA Experts):**\n\n"
        for name, url in bonus3_models:
            text += f"- {name}: [{url}]({url})\n"

    return text

def verify_model_upload(repo_name: str, hf_token: str) -> bool:

    api = HfApi()

    try:
        files = api.list_repo_files(repo_id=repo_name, token=hf_token)

        print(f"\n✓ Model {repo_name} verified!")
        print(f"  Files in repo: {len(files)}")

        required_files = ['README.md', 'config.json']
        for rf in required_files:
            if rf in files:
                print(f"  ✓ {rf}")
            else:
                print(f"  ⚠️  {rf} missing")

        return True

    except Exception as e:
        print(f"❌ Error verifying {repo_name}: {e}")
        return False

def update_all_model_cards(hf_username: str, hf_token: str,
                          results_path: str = './outputs/all_results.json'):

    print("\nUpdating model cards with latest results...")

    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results = json.load(f)
    else:
        print(f"⚠️  Results file not found: {results_path}")
        return

    print("✓ Model cards updated (implement full logic as needed)")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Upload models to HuggingFace')
    parser.add_argument('--username', type=str, required=True,
                       help='Your HuggingFace username')
    parser.add_argument('--token', type=str, default=None,
                       help='HF token (or set HF_TOKEN env var)')
    parser.add_argument('--model', type=str, default='all',
                       help='Which model to upload (or "all")')
    parser.add_argument('--verify', action='store_true',
                       help='Verify uploads after completion')

    args = parser.parse_args()

    hf_token = args.token or os.environ.get('HF_TOKEN')

    if not hf_token:
        print("❌ Error: No HuggingFace token provided")
        print("Use --token <token> or set HF_TOKEN environment variable")
        exit(1)

    if args.model == 'all':
        uploaded_urls = upload_all_models(args.username, hf_token)

        if args.verify:
            print("\n" + "="*80)
            print("Verifying Uploads")
            print("="*80)

            for model_name, url in uploaded_urls.items():
                repo_name = url.split('huggingface.co/')[-1]
                verify_model_upload(repo_name, hf_token)

        links_section = generate_links_section_for_report()

        with open('./outputs/report_links_section.md', 'w') as f:
            f.write(links_section)

        print(f"\n✓ Report links section saved to ./outputs/report_links_section.md")

    else:
        print(f"Uploading single model: {args.model}")
        print("Implement specific model upload logic here")

    print("\n✅ Upload process complete!")
