# Plots for model comparison and expert-usage analysis.
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

def visualize_expert_usage(usage_history: np.ndarray,
                          output_path: str = 'expert_usage.png',
                          title: str = 'Expert Usage Over Time'):

    print(f"\nGenerating expert usage visualization...")

    fig, ax = plt.subplots(figsize=(14, 8))

    im = ax.imshow(usage_history.T, aspect='auto', cmap='viridis', interpolation='nearest')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Number of Tokens', rotation=270, labelpad=20, fontsize=12)

    ax.set_xlabel('Training Step / Batch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Expert Index', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)

    ax.grid(False)

    num_experts = usage_history.shape[1]
    ax.set_yticks(range(num_experts))
    ax.set_yticklabels([f'Expert {i}' for i in range(num_experts)])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

def visualize_expert_distribution(usage_history: np.ndarray,
                                  output_path: str = 'expert_distribution.png'):

    print(f"\nGenerating expert distribution plot...")

    mean_usage = usage_history.mean(axis=0)
    std_usage = usage_history.std(axis=0)
    num_experts = len(mean_usage)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(num_experts)
    bars = ax.bar(x, mean_usage, yerr=std_usage, capsize=5,
                  color='steelblue', alpha=0.7, edgecolor='black')

    for i, (bar, val) in enumerate(zip(bars, mean_usage)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    ax.axhline(mean_usage.mean(), color='red', linestyle='--',
               linewidth=2, label=f'Mean: {mean_usage.mean():.1f}')

    ax.set_xlabel('Expert Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Token Count', fontsize=12, fontweight='bold')
    ax.set_title('Token Distribution Across Experts', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'E{i}' for i in range(num_experts)])
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

def plot_training_curves(train_losses: List[float],
                        val_losses: List[float],
                        output_path: str = 'training_curves.png',
                        title: str = 'Training Progress'):

    print(f"\nGenerating training curves...")

    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_losses, 'b-o', label='Training Loss',
            linewidth=2.5, markersize=7, alpha=0.8)
    ax.plot(epochs, val_losses, 'r-s', label='Validation Loss',
            linewidth=2.5, markersize=7, alpha=0.8)

    best_epoch = np.argmin(val_losses) + 1
    best_val = min(val_losses)
    ax.plot(best_epoch, best_val, 'g*', markersize=20,
            label=f'Best (Epoch {best_epoch})')

    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle='--')

    ax.annotate(f'Best: {best_val:.4f}',
               xy=(best_epoch, best_val),
               xytext=(best_epoch + 0.5, best_val + 0.05),
               fontsize=10,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

def plot_metrics_comparison(results_dict: Dict[str, Dict[str, float]],
                           output_path: str = 'metrics_comparison.png'):

    print(f"\nGenerating metrics comparison plot...")

    models = list(results_dict.keys())
    key_metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    colors = sns.color_palette("husl", len(models))

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]

        values = [results_dict[model].get(metric, 0) for model in models]

        bars = ax.bar(range(len(models)), values, color=colors, alpha=0.7, edgecolor='black')

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax.set_title(metric, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        best_idx = np.argmax(values)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)

    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

def plot_novel_ngrams(results_dict: Dict[str, Dict[str, float]],
                     output_path: str = 'novel_ngrams.png'):

    print(f"\nGenerating novel n-grams plot...")

    models = list(results_dict.keys())
    ngram_types = ['Novel 1-grams (%)', 'Novel 2-grams (%)',
                   'Novel 3-grams (%)', 'Novel 4-grams (%)']

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(ngram_types))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        values = [results_dict[model].get(ng, 0) for ng in ngram_types]
        offset = (i - len(models)/2) * width + width/2
        ax.bar(x + offset, values, width, label=model, alpha=0.8)

    ax.set_xlabel('N-gram Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage Novel (%)', fontsize=12, fontweight='bold')
    ax.set_title('Novel N-grams Comparison (Abstractiveness)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Unigrams', 'Bigrams', 'Trigrams', '4-grams'], fontsize=11)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

def plot_load_balancing_analysis(usage_history: np.ndarray,
                                 output_path: str = 'load_balance_analysis.png'):

    print(f"\nGenerating load balancing analysis...")

    num_steps, num_experts = usage_history.shape

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax1 = axes[0, 0]
    im = ax1.imshow(usage_history.T, aspect='auto', cmap='viridis')
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Expert Index')
    ax1.set_title('Expert Usage Heatmap')
    plt.colorbar(im, ax=ax1, label='Token Count')

    ax2 = axes[0, 1]
    mean_usage = usage_history.mean(axis=0)
    std_usage = usage_history.std(axis=0)
    x = np.arange(num_experts)
    ax2.bar(x, mean_usage, yerr=std_usage, capsize=5, alpha=0.7, color='steelblue')
    ax2.axhline(mean_usage.mean(), color='red', linestyle='--', label='Average')
    ax2.set_xlabel('Expert Index')
    ax2.set_ylabel('Average Token Count')
    ax2.set_title('Average Load per Expert')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    ax3 = axes[1, 0]
    for i in range(num_experts):
        ax3.plot(usage_history[:, i], alpha=0.6, label=f'Expert {i}')
    ax3.set_xlabel('Training Step')
    ax3.set_ylabel('Token Count')
    ax3.set_title('Expert Load Over Time')
    ax3.legend(ncol=2, fontsize=8)
    ax3.grid(alpha=0.3)

    ax4 = axes[1, 1]
    cv_over_time = []
    for step in range(num_steps):
        mean = usage_history[step].mean()
        std = usage_history[step].std()
        cv = std / (mean + 1e-9)
        cv_over_time.append(cv)

    ax4.plot(cv_over_time, linewidth=2, color='darkgreen')
    ax4.set_xlabel('Training Step')
    ax4.set_ylabel('Coefficient of Variation')
    ax4.set_title('Load Balancing Quality Over Time (lower is better)')
    ax4.grid(alpha=0.3)

    plt.suptitle('Load Balancing Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

    print(f"\nLoad Balancing Statistics:")
    print(f"  Mean CV: {np.mean(cv_over_time):.4f}")
    print(f"  Final CV: {cv_over_time[-1]:.4f}")
    print(f"  Mean load: {mean_usage.mean():.2f}")
    print(f"  Std load: {std_usage.mean():.2f}")

def plot_full_comparison(results_dict: Dict[str, Dict[str, float]],
                        output_dir: str = './outputs/visualizations'):

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print("Generating All Comparison Visualizations")
    print(f"{'='*80}")

    print("\n1. Main metrics comparison...")
    plot_metrics_comparison(
        results_dict,
        os.path.join(output_dir, 'metrics_comparison.png')
    )

    print("2. Novel n-grams comparison...")
    plot_novel_ngrams(
        results_dict,
        os.path.join(output_dir, 'novel_ngrams_comparison.png')
    )

    print("3. Radar chart...")
    plot_radar_chart(
        results_dict,
        os.path.join(output_dir, 'radar_comparison.png')
    )

    print("4. Comprehensive bar chart...")
    plot_all_metrics_grouped(
        results_dict,
        os.path.join(output_dir, 'all_metrics_grouped.png')
    )

    print(f"\n✓ All visualizations saved to {output_dir}")

def plot_radar_chart(results_dict: Dict[str, Dict[str, float]],
                    output_path: str = 'radar_chart.png'):

    from math import pi

    models = list(results_dict.keys())
    metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

    normalized_data = {}
    for model in models:
        normalized_data[model] = []
        for metric in metrics:
            value = results_dict[model].get(metric, 0)
            if 'ROUGE' in metric:
                norm_value = value / 50.0
            else:
                norm_value = value
            normalized_data[model].append(min(norm_value, 1.0))

    num_metrics = len(metrics)
    angles = [n / float(num_metrics) * 2 * pi for n in range(num_metrics)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    colors = sns.color_palette("husl", len(models))

    for idx, model in enumerate(models):
        values = normalized_data[model]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title('Model Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved radar chart to {output_path}")

def plot_all_metrics_grouped(results_dict: Dict[str, Dict[str, float]],
                             output_path: str = 'all_metrics_grouped.png'):

    models = list(results_dict.keys())
    all_metrics = list(next(iter(results_dict.values())).keys())

    important_metrics = [
        'ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1',
        'Compression Ratio', 'Extractiveness (%)',
        'Novel 1-grams (%)', 'Novel 2-grams (%)'
    ]

    metrics_to_plot = [m for m in important_metrics if m in all_metrics]

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(metrics_to_plot))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        values = [results_dict[model].get(m, 0) for m in metrics_to_plot]
        offset = (i - len(models)/2) * width + width/2
        ax.bar(x + offset, values, width, label=model, alpha=0.8)

    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Comprehensive Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved grouped metrics to {output_path}")

def plot_bonus1_comparison(results_dict: Dict[str, Dict[str, float]],
                          output_path: str = 'bonus1_comparison.png'):

    print(f"\nGenerating Bonus 1 comparison plot...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L']

    ax1 = axes[0]
    topk_with = [results_dict.get('TopK + LoadBalance', {}).get(m, 0) for m in metrics]
    topk_without = [results_dict.get('TopK - LoadBalance', {}).get(m, 0) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax1.bar(x - width/2, topk_with, width, label='With Load Balancing',
                    color='forestgreen', alpha=0.8)
    bars2 = ax1.bar(x + width/2, topk_without, width, label='Without Load Balancing',
                    color='coral', alpha=0.8)

    ax1.set_xlabel('Metrics', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax1.set_title('TopK Routing: Effect of Load Balancing', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    ax2 = axes[1]
    hash_with = [results_dict.get('Hash + LoadBalance', {}).get(m, 0) for m in metrics]
    hash_without = [results_dict.get('Hash - LoadBalance', {}).get(m, 0) for m in metrics]

    bars3 = ax2.bar(x - width/2, hash_with, width, label='With Load Balancing',
                    color='forestgreen', alpha=0.8)
    bars4 = ax2.bar(x + width/2, hash_without, width, label='Without Load Balancing',
                    color='coral', alpha=0.8)

    ax2.set_xlabel('Metrics', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax2.set_title('Hash Routing: Effect of Load Balancing', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('Bonus Task 1: Load Balancing Impact', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved to {output_path}")

if __name__ == "__main__":
    print("Testing visualization functions...")

    print("\n1. Testing expert usage visualization...")
    usage_history = np.random.randint(50, 150, size=(100, 8))
    visualize_expert_usage(usage_history, 'test_expert_usage.png')
    visualize_expert_distribution(usage_history, 'test_expert_dist.png')

    print("\n2. Testing training curves...")
    train_losses = [2.5, 2.0, 1.8, 1.6, 1.5, 1.45, 1.42, 1.40, 1.39, 1.38]
    val_losses = [2.3, 1.9, 1.7, 1.55, 1.5, 1.48, 1.47, 1.49, 1.50, 1.51]
    plot_training_curves(train_losses, val_losses, 'test_training_curves.png')

    print("\n3. Testing metrics comparison...")
    dummy_results = {
        'BART': {
            'ROUGE-1': 45.14, 'ROUGE-2': 22.27, 'ROUGE-L': 40.90,
            'BERTScore-F1': 0.853, 'Compression Ratio': 0.054,
            'Extractiveness (%)': 31.2, 'Novel 1-grams (%)': 27.4,
            'Novel 2-grams (%)': 73.3
        },
        'MoE-TopK': {
            'ROUGE-1': 31.89, 'ROUGE-2': 11.54, 'ROUGE-L': 25.75,
            'BERTScore-F1': 0.712, 'Compression Ratio': 0.054,
            'Extractiveness (%)': 35.8, 'Novel 1-grams (%)': 30.7,
            'Novel 2-grams (%)': 79.2
        },
        'MoE-Hash': {
            'ROUGE-1': 30.12, 'ROUGE-2': 10.89, 'ROUGE-L': 24.33,
            'BERTScore-F1': 0.698, 'Compression Ratio': 0.053,
            'Extractiveness (%)': 38.1, 'Novel 1-grams (%)': 29.8,
            'Novel 2-grams (%)': 77.5
        }
    }

    plot_metrics_comparison(dummy_results, 'test_metrics_comp.png')
    plot_novel_ngrams(dummy_results, 'test_novel_ngrams.png')
    plot_radar_chart(dummy_results, 'test_radar.png')

    print("\n4. Testing Bonus 1 comparison...")
    bonus1_results = {
        'TopK + LoadBalance': {
            'ROUGE-1': 31.89, 'ROUGE-2': 11.54, 'ROUGE-L': 25.75
        },
        'TopK - LoadBalance': {
            'ROUGE-1': 30.12, 'ROUGE-2': 10.23, 'ROUGE-L': 24.11
        },
        'Hash + LoadBalance': {
            'ROUGE-1': 30.45, 'ROUGE-2': 10.89, 'ROUGE-L': 24.67
        },
        'Hash - LoadBalance': {
            'ROUGE-1': 28.78, 'ROUGE-2': 9.56, 'ROUGE-L': 23.22
        }
    }

    plot_bonus1_comparison(bonus1_results, 'test_bonus1.png')

    print("\n5. Testing load balancing analysis...")
    plot_load_balancing_analysis(usage_history, 'test_load_balance.png')

    print("\n✅ All visualization tests complete!")
    print(f"Check current directory for test_*.png files")
