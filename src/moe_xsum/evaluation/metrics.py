# ROUGE, BLEU, BERTScore, compression, extractiveness and metric aggregation.
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
from rouge_score import rouge_scorer
import nltk

try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=True
    )

    scores = {
        'rouge1': [],
        'rouge2': [],
        'rougeL': []
    }

    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores['rouge1'].append(score['rouge1'].fmeasure)
        scores['rouge2'].append(score['rouge2'].fmeasure)
        scores['rougeL'].append(score['rougeL'].fmeasure)

    return {
        'ROUGE-1': np.mean(scores['rouge1']) * 100,
        'ROUGE-2': np.mean(scores['rouge2']) * 100,
        'ROUGE-L': np.mean(scores['rougeL']) * 100
    }

def compute_bertscore(predictions: List[str], references: List[str]) -> Dict[str, float]:
    try:
        from bert_score import score as bert_score

        P, R, F1 = bert_score(
            predictions,
            references,
            lang='en',
            verbose=False,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        return {
            'BERTScore-P': P.mean().item(),
            'BERTScore-R': R.mean().item(),
            'BERTScore-F1': F1.mean().item()
        }

    except ImportError:
        print("⚠️  Warning: bert_score not installed. Skipping BERTScore.")
        return {
            'BERTScore-P': 0.0,
            'BERTScore-R': 0.0,
            'BERTScore-F1': 0.0
        }

def compute_compression_ratio(predictions: List[str], sources: List[str]) -> float:
    ratios = []

    for pred, src in zip(predictions, sources):
        pred_words = len(pred.split())
        src_words = len(src.split())

        if src_words > 0:
            ratio = pred_words / src_words
            ratios.append(ratio)

    return np.mean(ratios) if ratios else 0.0

def compute_extractiveness(predictions: List[str], sources: List[str]) -> float:
    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words('english'))
    except:
        stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must', 'can'
        ])

    extractiveness_scores = []

    for pred, src in zip(predictions, sources):
        pred_words = set(pred.lower().split()) - stop_words
        src_words = set(src.lower().split()) - stop_words

        if len(pred_words) == 0:
            continue

        overlap = len(pred_words & src_words) / len(pred_words)
        extractiveness_scores.append(overlap)

    return np.mean(extractiveness_scores) * 100 if extractiveness_scores else 0.0

def compute_novel_ngrams(predictions: List[str], sources: List[str], n: int = 1) -> float:
    try:
        from nltk import ngrams
    except:
        def ngrams(tokens, n):
            return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    novel_counts = []

    for pred, src in zip(predictions, sources):
        pred_tokens = pred.lower().split()
        src_tokens = src.lower().split()

        if len(pred_tokens) < n:
            continue

        pred_ngrams = set(ngrams(pred_tokens, n))
        src_ngrams = set(ngrams(src_tokens, n))

        if len(pred_ngrams) == 0:
            continue

        novel = len(pred_ngrams - src_ngrams) / len(pred_ngrams)
        novel_counts.append(novel)

    return np.mean(novel_counts) * 100 if novel_counts else 0.0

def compute_summac(predictions: List[str], sources: List[str]) -> float:
    try:
        from summac.model_summac import SummaCZS

        model = SummaCZS(granularity="sentence", model_name="vitc")

        scores = []
        for pred, src in zip(predictions, sources):
            score = model.score([src], [pred])
            scores.append(score['score'])

        return np.mean(scores) * 100

    except ImportError:
        print("⚠️  Warning: summac not installed. Skipping factuality check.")
        return 0.0

def evaluate_all_metrics(predictions: List[str],
                        references: List[str],
                        sources: List[str],
                        compute_factuality: bool = False) -> Dict[str, float]:

    print("\n" + "="*80)
    print("Computing Evaluation Metrics")
    print("="*80)

    results = {}

    print("1. Computing ROUGE scores...")
    rouge_scores = compute_rouge(predictions, references)
    results.update(rouge_scores)

    print("2. Computing BERTScore...")
    bertscore = compute_bertscore(predictions, references)
    results.update(bertscore)

    print("3. Computing compression ratio...")
    compression = compute_compression_ratio(predictions, sources)
    results['Compression Ratio'] = compression

    print("4. Computing extractiveness...")
    extractiveness = compute_extractiveness(predictions, sources)
    results['Extractiveness (%)'] = extractiveness

    print("5. Computing novel n-grams...")
    for n in [1, 2, 3, 4]:
        novel = compute_novel_ngrams(predictions, sources, n)
        results[f'Novel {n}-grams (%)'] = novel

    print("6. Computing BLEU score...")
    results['BLEU'] = compute_bleu(predictions, references)

    if compute_factuality:
        print("7. Computing factuality (SummaC)...")
        factuality = compute_summac(predictions, sources)
        results['SummaC (%)'] = factuality

    print("\n" + "="*80)
    print("Evaluation Complete")
    print("="*80)

    print("\nResults:")
    print("-"*80)
    for metric, value in results.items():
        print(f"{metric:<30}: {value:>10.4f}")
    print("-"*80)

    return results

def select_samples_for_human_eval(predictions: List[str],
                                 references: List[str],
                                 sources: List[str],
                                 num_samples: int = 3) -> List[Dict]:
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)

    scores = []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)['rouge1'].fmeasure
        scores.append(score)

    scores = np.array(scores)

    selected_indices = []

    low_idx = np.argmin(scores)
    selected_indices.append(int(low_idx))

    median_score = np.median(scores)
    median_idx = np.argmin(np.abs(scores - median_score))
    selected_indices.append(int(median_idx))

    high_idx = np.argmax(scores)
    selected_indices.append(int(high_idx))

    samples = []
    for idx in selected_indices:
        samples.append({
            'index': idx,
            'source': sources[idx],
            'reference': references[idx],
            'prediction': predictions[idx],
            'rouge1_score': float(scores[idx])
        })

    return samples

def format_human_eval_sample(sample: Dict, sample_num: int) -> str:

    output = f"""
{'='*80}
SAMPLE {sample_num} (ROUGE-1: {sample['rouge1_score']:.3f})
{'='*80}

DOCUMENT (first 300 characters):
{sample['source'][:300]}...

REFERENCE SUMMARY:
{sample['reference']}

GENERATED SUMMARY:
{sample['prediction']}

EVALUATION (fill in your analysis):
1. Content Relevance (Does it capture main points?):
   [Your evaluation: Score 1-5, explanation]

2. Coherence (Does it flow well?):
   [Your evaluation: Score 1-5, explanation]

3. Fluency (Is it grammatically correct?):
   [Your evaluation: Score 1-5, explanation]

4. Factual Consistency (Are facts accurate?):
   [Your evaluation: Score 1-5, explanation]

OVERALL SCORE: [X/20]

{'='*80}
"""

    return output

def compute_bleu(predictions: List[str], references: List[str]) -> float:
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

        smoothing = SmoothingFunction().method1
        scores = []

        for pred, ref in zip(predictions, references):
            pred_tokens = pred.split()
            ref_tokens = [ref.split()]

            score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
            scores.append(score)

        return np.mean(scores) * 100

    except ImportError:
        print("⚠️  Warning: NLTK BLEU not available.")
        return 0.0

def evaluate_model_complete(predictions: List[str],
                           references: List[str],
                           sources: List[str],
                           model_name: str = "Model",
                           output_file: Optional[str] = None) -> Dict[str, float]:

    print(f"\n{'='*80}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*80}")
    print(f"Number of samples: {len(predictions)}")

    results = {}

    print("\n1. ROUGE scores...")
    rouge = compute_rouge(predictions, references)
    results.update(rouge)

    print("2. BERTScore...")
    bert = compute_bertscore(predictions, references)
    results.update(bert)

    print("3. Compression ratio...")
    compression = compute_compression_ratio(predictions, sources)
    results['Compression Ratio'] = compression

    print("4. Extractiveness...")
    extractiveness = compute_extractiveness(predictions, sources)
    results['Extractiveness (%)'] = extractiveness

    print("5. Novel n-grams...")
    for n in [1, 2, 3, 4]:
        novel = compute_novel_ngrams(predictions, sources, n)
        results[f'Novel {n}-grams (%)'] = novel

    print("6. BLEU score...")
    bleu = compute_bleu(predictions, references)
    results['BLEU'] = bleu

    print(f"\n{'='*80}")
    print(f"{model_name} - Evaluation Results")
    print(f"{'='*80}")

    print("\n📊 Lexical Overlap:")
    for key in ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BLEU']:
        if key in results:
            print(f"  {key:<20}: {results[key]:>8.2f}")

    print("\n📊 Semantic Similarity:")
    for key in ['BERTScore-P', 'BERTScore-R', 'BERTScore-F1']:
        if key in results:
            print(f"  {key:<20}: {results[key]:>8.4f}")

    print("\n📊 Document Properties:")
    print(f"  {'Compression Ratio':<20}: {results['Compression Ratio']:>8.4f}")
    print(f"  {'Extractiveness':<20}: {results['Extractiveness (%)']:>8.2f}%")

    print("\n📊 Abstraction (Novel N-grams):")
    for n in [1, 2, 3, 4]:
        key = f'Novel {n}-grams (%)'
        print(f"  {key:<20}: {results[key]:>8.2f}%")

    print("="*80)

    if output_file:
        with open(output_file, 'w') as f:
            f.write(f"{model_name} Evaluation Results\n")
            f.write("="*80 + "\n\n")
            for metric, value in results.items():
                f.write(f"{metric:<30}: {value:>10.4f}\n")

        print(f"\n✓ Results saved to {output_file}")

    return results

def compare_models(all_results: Dict[str, Dict[str, float]],
                  metrics_to_compare: List[str] = None) -> None:

    if not all_results:
        print("No results to compare")
        return

    if metrics_to_compare is None:
        metrics_to_compare = list(next(iter(all_results.values())).keys())

    print("\n" + "="*100)
    print("MODEL COMPARISON")
    print("="*100)

    models = list(all_results.keys())
    header = f"{'Metric':<25} | " + " | ".join([f"{m:>12}" for m in models])
    print(header)
    print("-"*100)

    for metric in metrics_to_compare:
        row = f"{metric:<25} | "
        for model in models:
            value = all_results[model].get(metric, 0)
            row += f"{value:>12.2f} | "
        print(row)

    print("="*100)

    key_metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

    print("\n🏆 Best Performers:")
    for metric in key_metrics:
        if metric in metrics_to_compare:
            best_model = max(models, key=lambda m: all_results[m].get(metric, 0))
            best_score = all_results[best_model].get(metric, 0)
            print(f"  {metric:<20}: {best_model} ({best_score:.2f})")

def save_evaluation_results(results: Dict[str, float],
                           predictions: List[str],
                           references: List[str],
                           sources: List[str],
                           output_dir: str,
                           model_name: str):
    import os
    import json

    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, f'{model_name}_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(output_dir, f'{model_name}_predictions.txt'), 'w') as f:
        for i, (pred, ref, src) in enumerate(zip(predictions, references, sources)):
            f.write(f"{'='*80}\n")
            f.write(f"Example {i+1}\n")
            f.write(f"{'='*80}\n")
            f.write(f"DOCUMENT: {src[:200]}...\n\n")
            f.write(f"REFERENCE: {ref}\n\n")
            f.write(f"PREDICTED: {pred}\n\n")

    samples = select_samples_for_human_eval(predictions, references, sources, num_samples=3)

    with open(os.path.join(output_dir, f'{model_name}_human_eval_samples.txt'), 'w') as f:
        for i, sample in enumerate(samples, 1):
            f.write(format_human_eval_sample(sample, i))

    print(f"\n✓ Evaluation results saved to {output_dir}")
    print(f"  - Metrics: {model_name}_metrics.json")
    print(f"  - Predictions: {model_name}_predictions.txt")
    print(f"  - Human eval samples: {model_name}_human_eval_samples.txt")

if __name__ == "__main__":

    predictions = [
        "A new species of dolphin was discovered in the Amazon.",
        "Scientists found evidence of climate change effects.",
        "The government announced new economic policies."
    ]

    references = [
        "Scientists discover new dolphin species in Amazon river.",
        "Climate change impact documented by researchers.",
        "Government reveals new economic policy measures."
    ]

    sources = [
        "Scientists have made an exciting discovery in the Amazon river. During a recent expedition, researchers found a new species of dolphin. This discovery is significant for biodiversity studies. The team spent months documenting the new species. The findings will be published in Nature journal next month." * 5,
        "New research shows the effects of climate change are becoming more evident. Scientists have gathered data over the past decade. The evidence points to rising temperatures and changing weather patterns. These changes affect ecosystems worldwide. Immediate action is needed to address the crisis." * 5,
        "The government has announced a series of new economic policies. These measures aim to boost economic growth and reduce unemployment. The finance minister presented the proposals today. Implementation will begin next quarter. Experts have mixed reactions to the announcement." * 5
    ]

    results = evaluate_all_metrics(predictions, references, sources)

    samples = select_samples_for_human_eval(predictions, references, sources, num_samples=3)

    print("\n" + "="*80)
    print("HUMAN EVALUATION SAMPLES")
    print("="*80)

    for i, sample in enumerate(samples, 1):
        print(format_human_eval_sample(sample, i))
