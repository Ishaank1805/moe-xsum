# SummaC-based factual-consistency scoring.
import torch
from typing import List, Dict
from tqdm import tqdm

def compute_summac_factuality(
    predictions: List[str],
    sources: List[str],
    model_type: str = "conv",
    batch_size: int = 8,
    use_gpu: bool = True,
    max_samples: int = None
) -> Dict[str, float]:

    try:
        from summac.model_summac import SummaCZS, SummaCConv
    except ImportError:
        print("❌ SummaC not installed!")
        print("   Install with: pip install summac")
        print("   Skipping factuality check...")
        return {
            'SummaC Score': 0.0,
            'error': 'summac not installed'
        }

    print(f"\n{'='*80}")
    print("Computing SummaC Factual Consistency Scores")
    print(f"{'='*80}")
    print(f"Model type: SummaC-{'Conv' if model_type == 'conv' else 'ZS'}")
    print(f"Device: {'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'}")
    print(f"Samples: {max_samples if max_samples else len(predictions)}")

    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

    if max_samples:
        predictions = predictions[:max_samples]
        sources = sources[:max_samples]

    print(f"\nLoading SummaC model...")
    try:
        if model_type == "conv":
            model = SummaCConv(
                models=["vitc"],
                bins='percentile',
                granularity="sentence",
                nli_labels="e",
                device=device,
                start_file="default",
                agg="mean"
            )
        else:
            model = SummaCZS(
                granularity="sentence",
                model_name="vitc",
                device=device
            )

        print(f"✓ Model loaded successfully")

    except Exception as e:
        print(f"❌ Failed to load SummaC model: {e}")
        return {
            'SummaC Score': 0.0,
            'error': str(e)
        }

    print(f"\nComputing consistency scores (batch_size={batch_size})...")

    all_scores = []
    num_batches = (len(predictions) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(predictions), batch_size),
                  desc="SummaC", total=num_batches):

        batch_preds = predictions[i:i+batch_size]
        batch_srcs = sources[i:i+batch_size]

        try:
            result = model.score(batch_srcs, batch_preds)

            batch_scores = result["scores"]
            all_scores.extend(batch_scores)

        except Exception as e:
            print(f"\n⚠️ Error processing batch {i//batch_size}: {e}")
            all_scores.extend([0.0] * len(batch_preds))

    import numpy as np

    mean_score = np.mean(all_scores)
    std_score = np.std(all_scores)
    median_score = np.median(all_scores)

    consistent = sum(1 for s in all_scores if s >= 0.5)
    inconsistent = len(all_scores) - consistent

    print(f"\n{'='*80}")
    print("SummaC Results")
    print(f"{'='*80}")
    print(f"Mean Score:       {mean_score:.4f} ({mean_score*100:.2f}%)")
    print(f"Median Score:     {median_score:.4f}")
    print(f"Std Dev:          {std_score:.4f}")
    print(f"Consistent:       {consistent}/{len(all_scores)} ({100*consistent/len(all_scores):.1f}%)")
    print(f"Inconsistent:     {inconsistent}/{len(all_scores)} ({100*inconsistent/len(all_scores):.1f}%)")
    print(f"{'='*80}")

    return {
        'SummaC Score': mean_score * 100,
        'SummaC Mean': mean_score,
        'SummaC Median': median_score,
        'SummaC Std': std_score,
        'Consistent (%)': 100 * consistent / len(all_scores),
        'Inconsistent (%)': 100 * inconsistent / len(all_scores)
    }

def quick_summac_test():

    print("\n" + "="*80)
    print("SummaC Quick Test")
    print("="*80)

    documents = [
        """Scientists are studying Mars to learn about the Red Planet and find landing sites
        for future missions. One possible site, known as Arcadia Planitia, is covered in 
        strange sinuous features. The shapes could be signs that the area is actually made 
        of glaciers, which are large masses of slow-moving ice. Arcadia Planitia is in Mars' 
        northern lowlands.""",

        """The new iPhone features a faster processor, improved camera system, and longer
        battery life. The device will be available in three colors and starts at $999. 
        Pre-orders begin next Friday."""
    ]

    summaries_good = [
        "Scientists are studying Arcadia Planitia on Mars, which may contain glaciers.",
        "The new iPhone has a better processor, camera, and battery, starting at $999."
    ]

    summaries_bad = [
        "Arcadia Planitia on Mars contains active volcanoes and water.",
        "The new iPhone costs $1999 and comes in 10 colors."
    ]

    print("\n1. Testing FACTUALLY CORRECT summaries...")
    results_good = compute_summac_factuality(
        summaries_good,
        documents,
        model_type="conv",
        batch_size=2,
        use_gpu=True
    )

    print("\n2. Testing FACTUALLY INCORRECT summaries...")
    results_bad = compute_summac_factuality(
        summaries_bad,
        documents,
        model_type="conv",
        batch_size=2,
        use_gpu=True
    )

    print("\n" + "="*80)
    print("Test Results")
    print("="*80)
    print(f"Good summaries score: {results_good['SummaC Score']:.2f}% (should be high)")
    print(f"Bad summaries score:  {results_bad['SummaC Score']:.2f}% (should be low)")

    if results_good['SummaC Score'] > results_bad['SummaC Score']:
        print("\n✅ SummaC is working correctly!")
    else:
        print("\n⚠️ Unexpected results - check installation")

    print("="*80)

def add_summac_to_evaluation(
    predictions: List[str],
    references: List[str],
    sources: List[str],
    existing_metrics: Dict[str, float],
    max_samples: int = 1000
) -> Dict[str, float]:

    print(f"\n{'='*60}")
    print("Adding SummaC Factuality Scores")
    print(f"{'='*60}")

    if len(predictions) > max_samples:
        print(f"⚠️  Processing only first {max_samples} samples (SummaC is slow)")
        print(f"   Full dataset would take ~{len(predictions) * 2 / 60:.0f} minutes")

    summac_results = compute_summac_factuality(
        predictions,
        sources,
        model_type="conv",
        batch_size=8,
        use_gpu=True,
        max_samples=max_samples
    )

    existing_metrics.update(summac_results)

    return existing_metrics

def integrate_summac_example():

    example_code = '''
# In your evaluation.py, replace the compute_summac function:

def evaluate_all_metrics(predictions: List[str],
                        references: List[str],
                        sources: List[str],
                        compute_factuality: bool = True) -> Dict[str, float]:
    """Compute all evaluation metrics."""
    
    results = {}
    
    # 1. ROUGE
    print("1. Computing ROUGE scores...")
    rouge_scores = compute_rouge(predictions, references)
    results.update(rouge_scores)
    
    # 2. BERTScore
    print("2. Computing BERTScore...")
    bertscore = compute_bertscore(predictions, references)
    results.update(bertscore)
    
    # 3. Compression ratio
    print("3. Computing compression ratio...")
    compression = compute_compression_ratio(predictions, sources)
    results['Compression Ratio'] = compression
    
    # 4. Extractiveness
    print("4. Computing extractiveness...")
    extractiveness = compute_extractiveness(predictions, sources)
    results['Extractiveness (%)'] = extractiveness
    
    # 5. Novel n-grams
    print("5. Computing novel n-grams...")
    for n in [1, 2, 3, 4]:
        novel = compute_novel_ngrams(predictions, sources, n)
        results[f'Novel {n}-grams (%)'] = novel
    
    # 6. SummaC Factuality (NEW - FIXED VERSION)
    if compute_factuality:
        print("6. Computing factuality (SummaC)...")
        from summac_evaluation import add_summac_to_evaluation
        
        results = add_summac_to_evaluation(
            predictions, references, sources, results,
            max_samples=1000  # Limit to 1000 for speed
        )
    
    return results
'''

    print(example_code)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test SummaC installation and functionality')
    parser.add_argument('--test', action='store_true', help='Run quick test')
    parser.add_argument('--install', action='store_true', help='Show installation instructions')
    parser.add_argument('--integrate', action='store_true', help='Show integration example')

    args = parser.parse_args()

    if args.install:
        print("\n" + "="*80)
        print("SummaC Installation Instructions")
        print("="*80)
        print("\n1. Install PyTorch first (if not already installed):")
        print("   pip install torch")
        print("\n2. Verify PyTorch works:")
        print("   python -c 'import torch; print(torch.__version__)'")
        print("\n3. Install SummaC:")
        print("   pip install summac")
        print("\n4. Test installation:")
        print("   python summac_evaluation.py --test")
        print("="*80)

    elif args.integrate:
        print("\n" + "="*80)
        print("Integration Example")
        print("="*80)
        integrate_summac_example()

    else:
        print("\n🧪 Running SummaC test...")
        quick_summac_test()

        print("\n" + "="*80)
        print("Next Steps")
        print("="*80)
        print("1. If test passed, integrate into your evaluation.py")
        print("2. Run: python summac_evaluation.py --integrate")
        print("3. Copy the integration code to your evaluation.py")
        print("="*80)
