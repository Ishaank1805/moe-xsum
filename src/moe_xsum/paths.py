# Portable output/cache directory layout and Hugging Face environment setup.
import os

BASE_DIR = os.environ.get("MOE_XSUM_HOME", os.path.abspath("runs"))

PROJECT_DIR = BASE_DIR
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")

CACHE_DIR = os.path.join(PROJECT_DIR, "cache")
HF_CACHE_DIR = os.path.join(CACHE_DIR, "huggingface")
DATASET_CACHE_DIR = os.path.join(CACHE_DIR, "datasets")

BASELINES_DIR = os.path.join(OUTPUTS_DIR, "baselines")
BART_DIR = os.path.join(BASELINES_DIR, "bart")
T5_DIR = os.path.join(BASELINES_DIR, "t5_lora")
LLAMA_DIR = os.path.join(BASELINES_DIR, "llama_lora")

MOE_TOPK_DIR = os.path.join(OUTPUTS_DIR, "moe_topk")
MOE_HASH_DIR = os.path.join(OUTPUTS_DIR, "moe_hash")

BONUS1_DIR = os.path.join(OUTPUTS_DIR, "bonus1")
TOPK_WITH_LB_DIR = os.path.join(BONUS1_DIR, "topk_with_lb")
TOPK_WITHOUT_LB_DIR = os.path.join(BONUS1_DIR, "topk_without_lb")
HASH_WITH_LB_DIR = os.path.join(BONUS1_DIR, "hash_with_lb")
HASH_WITHOUT_LB_DIR = os.path.join(BONUS1_DIR, "hash_without_lb")

BONUS2_DIR = os.path.join(OUTPUTS_DIR, "bonus2")
STANDARD_MHA_DIR = os.path.join(BONUS2_DIR, "standard_mha")

BONUS3_DIR = os.path.join(OUTPUTS_DIR, "bonus3")
LORA_EXPERTS_DIR = os.path.join(BONUS3_DIR, "lora_experts")

FINAL_RESULTS_DIR = os.path.join(OUTPUTS_DIR, "final_results")
ALL_RESULTS_JSON = os.path.join(OUTPUTS_DIR, "all_results.json")
REPORT_TEMPLATE = os.path.join(OUTPUTS_DIR, "report_template.md")
HF_LINKS_JSON = os.path.join(OUTPUTS_DIR, "huggingface_links.json")

ALL_DIRECTORIES = [
    PROJECT_DIR, OUTPUTS_DIR, CACHE_DIR, HF_CACHE_DIR, DATASET_CACHE_DIR,
    BASELINES_DIR, BART_DIR, T5_DIR, LLAMA_DIR, MOE_TOPK_DIR, MOE_HASH_DIR,
    BONUS1_DIR, TOPK_WITH_LB_DIR, TOPK_WITHOUT_LB_DIR, HASH_WITH_LB_DIR,
    HASH_WITHOUT_LB_DIR, BONUS2_DIR, STANDARD_MHA_DIR, BONUS3_DIR,
    LORA_EXPERTS_DIR, FINAL_RESULTS_DIR,
]

def setup_environment_variables():
    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_DATASETS_CACHE", DATASET_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_CACHE_DIR, "hub"))

def setup_all_directories(verbose=False):
    setup_environment_variables()
    for directory in ALL_DIRECTORIES:
        os.makedirs(directory, exist_ok=True)
        if verbose:
            print(f"  ready: {directory}")
    return OUTPUTS_DIR

def get_path_info():
    return {
        "base": BASE_DIR,
        "outputs": OUTPUTS_DIR,
        "cache": CACHE_DIR,
        "datasets": DATASET_CACHE_DIR,
    }

if __name__ == "__main__":
    setup_all_directories(verbose=True)
    print("output root:", OUTPUTS_DIR)
