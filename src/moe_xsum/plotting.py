# Standalone plotting helpers for training curves and routing balance.
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
import glob

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class CompleteMoEVisualizer:

    def __init__(self, output_dir: str = "assignment_plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        print(f"📊 Plots will be saved to: {self.output_dir}")

    def load_all_metrics(self, outputs_dir: str = "outputs") -> Dict[str, Dict[str, float]]:
        metrics_dict = {}
        outputs_path = Path(outputs_dir)

        if not outputs_path.exists():
            print(f"⚠️  Warning: {outputs_dir} directory not found")
            return metrics_dict

        json_files = list(outputs_path.glob("*.json"))
        print(f"\n📂 Loading metrics from {len(json_files)} files in {outputs_dir}/")

        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    for model_name, model_metrics in data.items():
                        metrics_dict[model_name] = model_metrics
                        print(f"  ✓ Loaded: {model_name}")
            except Exception as e:
                print(f"  ✗ Failed to load {json_file}: {e}")

        return metrics_dict

    def plot_metrics_comparison(self, metrics_dict: Dict[str, Dict[str, float]]):
        if not metrics_dict:
            print("⚠️  No metrics to plot")
            return

        models = list(metrics_dict.keys())
        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics):
            values = [metrics_dict[model].get(metric, 0) for model in models]

            colors = sns.color_palette("husl", len(models))
            bars = axes[idx].bar(models, values, color=colors, edgecolor='black', linewidth=1.5)

            axes[idx].set_title(f'{metric} Comparison', fontsize=14, fontweight='bold', pad=15)
            axes[idx].set_ylabel('Score', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Model', fontsize=12, fontweight='bold')
            axes[idx].tick_params(axis='x', rotation=45, labelsize=9)
            axes[idx].grid(True, alpha=0.3, axis='y', linestyle='--')

            for bar in bars:
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                             f'{height:.2f}',
                             ha='center', va='bottom', fontweight='bold', fontsize=10)

        plt.suptitle('Model Performance Comparison - All Metrics',
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        save_path = self.output_dir / "01_all_metrics_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_rouge_grouped(self, metrics_dict: Dict[str, Dict[str, float]]):
        if not metrics_dict:
            return

        models = list(metrics_dict.keys())
        rouge_metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L']

        x = np.arange(len(models))
        width = 0.25

        fig, ax = plt.subplots(figsize=(16, 7))

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        for idx, metric in enumerate(rouge_metrics):
            values = [metrics_dict[model].get(metric, 0) for model in models]
            offset = width * (idx - 1)
            bars = ax.bar(x + offset, values, width, label=metric, color=colors[idx],
                         edgecolor='black', linewidth=1)

            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xlabel('Models', fontsize=13, fontweight='bold')
        ax.set_ylabel('ROUGE Score', fontsize=13, fontweight='bold')
        ax.set_title('ROUGE Scores Comparison - Grouped by Metric',
                    fontsize=15, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
        ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')

        plt.tight_layout()
        save_path = self.output_dir / "02_rouge_grouped_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_compression_extractiveness(self, metrics_dict: Dict[str, Dict[str, float]]):
        if not metrics_dict:
            return

        models = list(metrics_dict.keys())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        compression = [metrics_dict[model].get('Compression-Ratio', 0) for model in models]
        if any(compression):
            colors1 = sns.color_palette("coolwarm", len(models))
            bars1 = ax1.bar(models, compression, color=colors1, edgecolor='black', linewidth=1.5)
            ax1.set_title('Compression Ratio by Model', fontsize=14, fontweight='bold', pad=15)
            ax1.set_ylabel('Compression Ratio (Summary/Document)', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax1.tick_params(axis='x', rotation=45, labelsize=10)
            ax1.grid(True, alpha=0.3, axis='y', linestyle='--')

            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontweight='bold', fontsize=10)
        else:
            ax1.text(0.5, 0.5, 'No Compression Data Available',
                    ha='center', va='center', transform=ax1.transAxes, fontsize=14)

        extractiveness = [metrics_dict[model].get('Extractiveness', 0) for model in models]
        if any(extractiveness):
            colors2 = sns.color_palette("viridis", len(models))
            bars2 = ax2.bar(models, extractiveness, color=colors2, edgecolor='black', linewidth=1.5)
            ax2.set_title('Extractiveness by Model', fontsize=14, fontweight='bold', pad=15)
            ax2.set_ylabel('Extractiveness (%)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax2.tick_params(axis='x', rotation=45, labelsize=10)
            ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontweight='bold', fontsize=10)
        else:
            ax2.text(0.5, 0.5, 'No Extractiveness Data Available',
                    ha='center', va='center', transform=ax2.transAxes, fontsize=14)

        plt.tight_layout()
        save_path = self.output_dir / "03_compression_extractiveness.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_model_ranking(self, metrics_dict: Dict[str, Dict[str, float]]):
        if not metrics_dict:
            return

        models = list(metrics_dict.keys())
        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

        rankings = {}
        for metric in metrics:
            values = [(model, metrics_dict[model].get(metric, 0)) for model in models]
            sorted_values = sorted(values, key=lambda x: x[1], reverse=True)
            rankings[metric] = {model: rank+1 for rank, (model, _) in enumerate(sorted_values)}

        heatmap_data = []
        for model in models:
            row = [rankings[metric][model] for metric in metrics]
            heatmap_data.append(row)

        fig, ax = plt.subplots(figsize=(10, max(6, len(models) * 0.5)))

        im = ax.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=len(models))

        ax.set_xticks(np.arange(len(metrics)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
        ax.set_yticklabels(models, fontsize=10)

        for i in range(len(models)):
            for j in range(len(metrics)):
                rank = heatmap_data[i][j]
                color = 'white' if rank > len(models) // 2 else 'black'
                text = ax.text(j, i, f'#{rank}', ha='center', va='center',
                             color=color, fontsize=12, fontweight='bold')

        ax.set_title('Model Ranking Across Metrics (Lower = Better)',
                    fontsize=14, fontweight='bold', pad=15)
        plt.colorbar(im, ax=ax, label='Rank')
        plt.tight_layout()

        save_path = self.output_dir / "04_model_ranking_heatmap.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_load_balancing_comparison(self, metrics_dict: Dict[str, Dict[str, float]]):

        comparisons = []

        if 'MoE-TopK' in metrics_dict and 'TopK-WITHOUT-LB' in metrics_dict:
            comparisons.append(('TopK', 'MoE-TopK', 'TopK-WITHOUT-LB'))

        if 'MoE-Hash' in metrics_dict and 'Hash-WITHOUT-LB' in metrics_dict:
            comparisons.append(('Hash', 'MoE-Hash', 'Hash-WITHOUT-LB'))

        if not comparisons:
            print("⚠️  No load balancing comparison data found")
            return

        fig, axes = plt.subplots(1, len(comparisons), figsize=(8 * len(comparisons), 6))
        if len(comparisons) == 1:
            axes = [axes]

        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']

        for idx, (routing_name, with_lb, without_lb) in enumerate(comparisons):
            x = np.arange(len(metrics))
            width = 0.35

            with_values = [metrics_dict[with_lb].get(m, 0) for m in metrics]
            without_values = [metrics_dict[without_lb].get(m, 0) for m in metrics]

            bars1 = axes[idx].bar(x - width/2, with_values, width,
                                 label='With LB', color='#4ECDC4',
                                 edgecolor='black', linewidth=1)
            bars2 = axes[idx].bar(x + width/2, without_values, width,
                                 label='Without LB', color='#FF6B6B',
                                 edgecolor='black', linewidth=1)

            axes[idx].set_xlabel('Metrics', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Score', fontsize=12, fontweight='bold')
            axes[idx].set_title(f'Load Balancing Impact - {routing_name} Routing',
                              fontsize=13, fontweight='bold', pad=10)
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(metrics, fontsize=10)
            axes[idx].legend(fontsize=11)
            axes[idx].grid(True, alpha=0.3, axis='y', linestyle='--')

            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                                 f'{height:.1f}',
                                 ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.suptitle('BONUS 1: Impact of Load Balancing',
                    fontsize=15, fontweight='bold', y=0.995)
        plt.tight_layout()

        save_path = self.output_dir / "05_bonus1_load_balancing.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_gqa_comparison(self, metrics_dict: Dict[str, Dict[str, float]]):

        if 'MoE-GQA' not in metrics_dict or 'Standard-MHA' not in metrics_dict:
            print("⚠️  No GQA comparison data found")
            return

        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']
        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        gqa_values = [metrics_dict['MoE-GQA'].get(m, 0) for m in metrics]
        mha_values = [metrics_dict['Standard-MHA'].get(m, 0) for m in metrics]

        bars1 = ax.bar(x - width/2, gqa_values, width, label='GQA (Grouped Query)',
                      color='#95E1D3', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, mha_values, width, label='MHA (Multi-Head)',
                      color='#F38181', edgecolor='black', linewidth=1.5)

        ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
        ax.set_ylabel('Score', fontsize=13, fontweight='bold')
        ax.set_title('BONUS 2: Grouped Query Attention vs Standard Multi-Head Attention',
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')

        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            h1, h2 = bar1.get_height(), bar2.get_height()
            ax.text(bar1.get_x() + bar1.get_width()/2., h1,
                   f'{h1:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax.text(bar2.get_x() + bar2.get_width()/2., h2,
                   f'{h2:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

            if h2 > 0:
                diff = ((h1 - h2) / h2) * 100
                color = 'green' if diff > 0 else 'red'
                ax.text(i, max(h1, h2) * 1.05, f'{diff:+.1f}%',
                       ha='center', va='bottom', fontsize=9, color=color, fontweight='bold')

        plt.tight_layout()
        save_path = self.output_dir / "06_bonus2_gqa_vs_mha.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_lora_comparison(self, metrics_dict: Dict[str, Dict[str, float]]):

        if 'MoE-LoRA-Experts' not in metrics_dict or 'MoE-TopK' not in metrics_dict:
            print("⚠️  No LoRA comparison data found")
            return

        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1']
        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        lora_values = [metrics_dict['MoE-LoRA-Experts'].get(m, 0) for m in metrics]
        regular_values = [metrics_dict['MoE-TopK'].get(m, 0) for m in metrics]

        bars1 = ax.bar(x - width/2, lora_values, width, label='LoRA Experts (30-40% fewer params)',
                      color='#A8E6CF', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, regular_values, width, label='Regular Experts',
                      color='#FFD3B6', edgecolor='black', linewidth=1.5)

        ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
        ax.set_ylabel('Score', fontsize=13, fontweight='bold')
        ax.set_title('BONUS 3: LoRA Experts vs Regular Experts (Parameter Efficiency)',
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')

        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        save_path = self.output_dir / "07_bonus3_lora_experts.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def plot_summary_table(self, metrics_dict: Dict[str, Dict[str, float]]):
        if not metrics_dict:
            return

        models = list(metrics_dict.keys())
        metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BERTScore-F1',
                   'Compression-Ratio', 'Extractiveness']

        table_data = []
        for model in models:
            row = [model]
            for metric in metrics:
                value = metrics_dict[model].get(metric, 0)
                if metric == 'Compression-Ratio':
                    row.append(f'{value:.4f}' if value > 0 else 'N/A')
                elif metric == 'Extractiveness':
                    row.append(f'{value:.1f}%' if value > 0 else 'N/A')
                else:
                    row.append(f'{value:.2f}')
            table_data.append(row)

        fig, ax = plt.subplots(figsize=(16, max(6, len(models) * 0.5)))
        ax.axis('tight')
        ax.axis('off')

        headers = ['Model'] + metrics
        table = ax.table(cellText=table_data, colLabels=headers,
                        cellLoc='center', loc='center',
                        colWidths=[0.2] + [0.13] * len(metrics))

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4ECDC4')
            cell.set_text_props(weight='bold', color='white', fontsize=11)

        for i in range(1, len(table_data) + 1):
            for j in range(len(headers)):
                cell = table[(i, j)]
                if i % 2 == 0:
                    cell.set_facecolor('#F7F7F7')
                else:
                    cell.set_facecolor('white')

        plt.title('Complete Model Performance Summary Table',
                 fontsize=15, fontweight='bold', pad=20)

        save_path = self.output_dir / "08_summary_table.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

    def generate_all_plots(self):
        print("\n" + "="*80)
        print("🎨 GENERATING ALL PLOTS FOR MOE ASSIGNMENT")
        print("="*80)

        metrics_dict = self.load_all_metrics()

        if not metrics_dict:
            print("\n❌ No metrics found! Make sure you have JSON files in the 'outputs/' directory")
            return

        print(f"\n📊 Found {len(metrics_dict)} models to visualize")
        print("="*80)

        print("\n1️⃣  Generating main metrics comparison...")
        self.plot_metrics_comparison(metrics_dict)

        print("2️⃣  Generating ROUGE grouped comparison...")
        self.plot_rouge_grouped(metrics_dict)

        print("3️⃣  Generating compression and extractiveness...")
        self.plot_compression_extractiveness(metrics_dict)

        print("4️⃣  Generating model ranking heatmap...")
        self.plot_model_ranking(metrics_dict)

        print("5️⃣  Generating load balancing comparison (Bonus 1)...")
        self.plot_load_balancing_comparison(metrics_dict)

        print("6️⃣  Generating GQA vs MHA comparison (Bonus 2)...")
        self.plot_gqa_comparison(metrics_dict)

        print("7️⃣  Generating LoRA experts comparison (Bonus 3)...")
        self.plot_lora_comparison(metrics_dict)

        print("8️⃣  Generating summary table...")
        self.plot_summary_table(metrics_dict)

        print("\n" + "="*80)
        print(f"✅ ALL PLOTS GENERATED SUCCESSFULLY!")
        print(f"📁 Location: {self.output_dir.absolute()}")
        print("="*80)

        print("\n📋 Generated Plots:")
        for i, plot_file in enumerate(sorted(self.output_dir.glob("*.png")), 1):
            print(f"  {i}. {plot_file.name}")

        print("\n💡 Use these plots in your assignment report!")

def main():
    visualizer = CompleteMoEVisualizer(output_dir="assignment_plots")
    visualizer.generate_all_plots()

    print("\n" + "="*80)
    print("🎉 DONE! All visualizations are ready for your report.")
    print("="*80)

if __name__ == "__main__":
    main()
