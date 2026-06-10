# Hugging Face upload helper for the Llama baseline.
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "./runs/outputs/baselines/llama_lora"

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, model_path)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)

print("\nPushing to HuggingFace Hub...")
hf_repo = "Ishaank18/llama-1b-xsum-lora"

model.push_to_hub(hf_repo)
tokenizer.push_to_hub(hf_repo)

print(f"\n✅ Done! Model available at: https://huggingface.co/{hf_repo}")
