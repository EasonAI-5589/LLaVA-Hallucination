#!/usr/bin/env python3
"""
Analyze KL divergence differences between correct and hallucination samples
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import sys

def load_data(kl_csv_path, mapping_json_path):
    """Load KL stats and sample mappings"""
    # Load KL divergence data
    df_kl = pd.read_csv(kl_csv_path,
                        header=None,
                        names=['step', 'layer', 'mu_mean', 'mu_var', 'kl_div', 'var_mean', 'var_var'])

    # Convert all numeric columns (they might be read as strings)
    numeric_cols = ['step', 'layer', 'mu_mean', 'mu_var', 'kl_div', 'var_mean', 'var_var']
    for col in numeric_cols:
        df_kl[col] = pd.to_numeric(df_kl[col], errors='coerce')

    # Remove any rows with NaN (header rows or invalid data)
    df_kl = df_kl.dropna(subset=['step', 'layer', 'kl_div'])
    df_kl['step'] = df_kl['step'].astype(int)
    df_kl['layer'] = df_kl['layer'].astype(int)

    # Load sample mapping (which step corresponds to which question)
    with open(mapping_json_path, 'r') as f:
        mappings = json.load(f)

    return df_kl, mappings


def analyze_kl_by_correctness(df_kl, mappings):
    """
    Analyze KL divergence patterns for correct vs incorrect (hallucination) samples
    """
    # Separate correct and incorrect samples
    correct_steps = [m['kl_step'] for m in mappings if m['is_correct'] and m['kl_step'] is not None]
    incorrect_steps = [m['kl_step'] for m in mappings if not m['is_correct'] and m['kl_step'] is not None]

    print(f"Correct samples: {len(correct_steps)}")
    print(f"Incorrect samples (hallucinations): {len(incorrect_steps)}")

    # Filter KL data
    df_correct = df_kl[df_kl['step'].isin(correct_steps)]
    df_incorrect = df_kl[df_kl['step'].isin(incorrect_steps)]

    return df_correct, df_incorrect


def compute_statistics(df_correct, df_incorrect):
    """Compute statistical measures"""
    print("\n" + "="*80)
    print("Statistical Analysis")
    print("="*80)

    # Layer-wise KL divergence comparison
    print("\nLayer-wise KL Divergence (mean ± std):")
    print(f"{'Layer':<8} {'Correct':>20} {'Incorrect':>20} {'Difference':>15} {'p-value':>10}")
    print("-" * 80)

    from scipy import stats

    results = []
    for layer in sorted(df_correct['layer'].unique()):
        kl_correct = df_correct[df_correct['layer'] == layer]['kl_div'].values
        kl_incorrect = df_incorrect[df_incorrect['layer'] == layer]['kl_div'].values

        if len(kl_correct) > 0 and len(kl_incorrect) > 0:
            mean_c = np.mean(kl_correct)
            std_c = np.std(kl_correct)
            mean_i = np.mean(kl_incorrect)
            std_i = np.std(kl_incorrect)
            diff = mean_i - mean_c

            # t-test
            t_stat, p_value = stats.ttest_ind(kl_correct, kl_incorrect)

            print(f"{layer:<8} {mean_c:>8.2f} ± {std_c:<8.2f} {mean_i:>8.2f} ± {std_i:<8.2f} {diff:>14.2f} {p_value:>13.4e}")

            results.append({
                'layer': layer,
                'correct_mean': mean_c,
                'correct_std': std_c,
                'incorrect_mean': mean_i,
                'incorrect_std': std_i,
                'diff': diff,
                'p_value': p_value
            })

    # Find discriminative layers (significant difference)
    print("\n" + "="*80)
    print("Most Discriminative Layers (p < 0.05 and |diff| > threshold)")
    print("="*80)

    results_df = pd.DataFrame(results)
    significant = results_df[results_df['p_value'] < 0.05].copy()
    significant['abs_diff'] = significant['diff'].abs()
    significant = significant.sort_values('abs_diff', ascending=False)

    if len(significant) > 0:
        print(f"\n{len(significant)} layers show significant differences:")
        for _, row in significant.head(10).iterrows():
            direction = "↑" if row['diff'] > 0 else "↓"
            print(f"  Layer {int(row['layer']):2d}: {direction} {abs(row['diff']):7.2f} (p={row['p_value']:.4e})")
    else:
        print("No statistically significant differences found")

    return results_df


def create_visualizations(df_correct, df_incorrect, results_df, output_path='kl_hallucination_analysis.png'):
    """Create comprehensive visualizations"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Layer-wise KL divergence comparison (mean)
    ax1 = axes[0, 0]
    layer_correct = df_correct.groupby('layer')['kl_div'].mean()
    layer_incorrect = df_incorrect.groupby('layer')['kl_div'].mean()

    x = layer_correct.index
    width = 0.35
    ax1.bar(x - width/2, layer_correct.values, width, label='Correct', alpha=0.8, color='green')
    ax1.bar(x + width/2, layer_incorrect.values, width, label='Hallucination', alpha=0.8, color='red')
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Mean KL Divergence')
    ax1.set_title('KL Divergence by Layer: Correct vs Hallucination')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Difference plot
    ax2 = axes[0, 1]
    if 'diff' in results_df.columns:
        colors = ['red' if d > 0 else 'green' for d in results_df['diff']]
        ax2.bar(results_df['layer'], results_df['diff'], color=colors, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Layer')
        ax2.set_ylabel('KL Difference (Hallucination - Correct)')
        ax2.set_title('KL Divergence Difference by Layer')
        ax2.grid(True, alpha=0.3)

    # 3. Box plot for selected layers
    ax3 = axes[0, 2]
    # Select layers with largest differences
    if len(results_df) > 0:
        top_layers = results_df.nlargest(5, 'diff' if 'diff' in results_df.columns else 'layer')['layer'].values
        data_to_plot = []
        labels = []
        for layer in sorted(top_layers):
            kl_c = df_correct[df_correct['layer'] == layer]['kl_div'].values
            kl_i = df_incorrect[df_incorrect['layer'] == layer]['kl_div'].values
            if len(kl_c) > 0:
                data_to_plot.append(kl_c)
                labels.append(f'L{int(layer)}-C')
            if len(kl_i) > 0:
                data_to_plot.append(kl_i)
                labels.append(f'L{int(layer)}-H')

        if data_to_plot:
            bp = ax3.boxplot(data_to_plot, labels=labels, patch_artist=True)
            for i, patch in enumerate(bp['boxes']):
                if '-C' in labels[i]:
                    patch.set_facecolor('lightgreen')
                else:
                    patch.set_facecolor('lightcoral')
            ax3.set_ylabel('KL Divergence')
            ax3.set_title('KL Distribution: Top 5 Discriminative Layers')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)

    # 4. Cumulative KL across layers
    ax4 = axes[1, 0]
    cumulative_correct = df_correct.groupby('layer')['kl_div'].mean().cumsum()
    cumulative_incorrect = df_incorrect.groupby('layer')['kl_div'].mean().cumsum()
    ax4.plot(cumulative_correct.index, cumulative_correct.values, marker='o',
             label='Correct', color='green', linewidth=2)
    ax4.plot(cumulative_incorrect.index, cumulative_incorrect.values, marker='s',
             label='Hallucination', color='red', linewidth=2)
    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Cumulative KL Divergence')
    ax4.set_title('Cumulative KL Divergence Across Layers')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Statistical significance heatmap
    ax5 = axes[1, 1]
    if len(results_df) > 0 and 'p_value' in results_df.columns:
        sig_map = results_df['p_value'].apply(lambda p: -np.log10(p) if p > 0 else 10)
        colors_sig = ['red' if p < 0.05 else 'gray' for p in results_df['p_value']]
        ax5.bar(results_df['layer'], sig_map, color=colors_sig, alpha=0.7)
        ax5.axhline(y=-np.log10(0.05), color='blue', linestyle='--',
                    linewidth=2, label='p=0.05 threshold')
        ax5.set_xlabel('Layer')
        ax5.set_ylabel('-log10(p-value)')
        ax5.set_title('Statistical Significance by Layer')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

    # 6. Variance comparison
    ax6 = axes[1, 2]
    var_correct = df_correct.groupby('layer')['kl_div'].std()
    var_incorrect = df_incorrect.groupby('layer')['kl_div'].std()
    x = var_correct.index
    ax6.plot(x, var_correct.values, marker='o', label='Correct', color='green', linewidth=2)
    ax6.plot(x, var_incorrect.values, marker='s', label='Hallucination', color='red', linewidth=2)
    ax6.set_xlabel('Layer')
    ax6.set_ylabel('Std Dev of KL Divergence')
    ax6.set_title('KL Divergence Variability by Layer')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")


def generate_report(df_correct, df_incorrect, results_df, mappings):
    """Generate text report"""
    print("\n" + "="*80)
    print("HALLUCINATION DETECTION via KL DIVERGENCE - SUMMARY REPORT")
    print("="*80)

    total_correct = sum(1 for m in mappings if m['is_correct'])
    total_incorrect = sum(1 for m in mappings if not m['is_correct'])
    total = len(mappings)

    print(f"\nDataset Statistics:")
    print(f"  Total samples: {total}")
    print(f"  Correct predictions: {total_correct} ({100*total_correct/total:.1f}%)")
    print(f"  Incorrect predictions (hallucinations): {total_incorrect} ({100*total_incorrect/total:.1f}%)")

    # Overall KL divergence
    overall_kl_correct = df_correct['kl_div'].mean()
    overall_kl_incorrect = df_incorrect['kl_div'].mean()
    overall_diff = overall_kl_incorrect - overall_kl_correct

    print(f"\nOverall KL Divergence:")
    print(f"  Correct samples: {overall_kl_correct:.2f} (±{df_correct['kl_div'].std():.2f})")
    print(f"  Hallucination samples: {overall_kl_incorrect:.2f} (±{df_incorrect['kl_div'].std():.2f})")
    print(f"  Difference: {overall_diff:.2f} ({'+' if overall_diff > 0 else ''}{100*overall_diff/overall_kl_correct:.1f}%)")

    if overall_diff > 0:
        print("\n  → Hallucinations show HIGHER KL divergence (more distribution shift)")
    else:
        print("\n  → Hallucinations show LOWER KL divergence (less distribution shift)")

    # Find best discriminative layers
    if len(results_df) > 0 and 'p_value' in results_df.columns:
        significant = results_df[results_df['p_value'] < 0.01].copy()
        if len(significant) > 0:
            significant['abs_diff'] = significant['diff'].abs()
            best_layer = significant.loc[significant['abs_diff'].idxmax()]

            print(f"\nBest Discriminative Layer:")
            print(f"  Layer {int(best_layer['layer'])}")
            print(f"  Correct KL: {best_layer['correct_mean']:.2f}")
            print(f"  Hallucination KL: {best_layer['incorrect_mean']:.2f}")
            print(f"  Difference: {best_layer['diff']:.2f}")
            print(f"  p-value: {best_layer['p_value']:.4e}")

    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    if len(results_df) > 0:
        sig_count = sum(results_df['p_value'] < 0.05)
        if sig_count > 5:
            print(f"\n✓ Found {sig_count} layers with significant KL divergence differences")
            print("  → KL divergence shows promise as a hallucination detector")
            print("  → Consider using these layers for hallucination detection")
        elif sig_count > 0:
            print(f"\n⚠ Found {sig_count} layers with significant differences (limited)")
            print("  → KL divergence may provide weak signals")
            print("  → Combine with other features for better detection")
        else:
            print("\n✗ No statistically significant differences found")
            print("  → KL divergence alone may not be sufficient for hallucination detection")
            print("  → Consider other metrics or combining multiple indicators")


def main(kl_csv_path, mapping_json_path):
    """Main analysis pipeline"""
    print("Loading data...")
    df_kl, mappings = load_data(kl_csv_path, mapping_json_path)

    print(f"Loaded {len(df_kl)} KL measurements for {len(mappings)} samples")

    # Separate by correctness
    df_correct, df_incorrect = analyze_kl_by_correctness(df_kl, mappings)

    if len(df_correct) == 0 or len(df_incorrect) == 0:
        print("Error: Need both correct and incorrect samples for comparison")
        return

    # Compute statistics
    results_df = compute_statistics(df_correct, df_incorrect)

    # Create visualizations
    create_visualizations(df_correct, df_incorrect, results_df)

    # Generate report
    generate_report(df_correct, df_incorrect, results_df, mappings)

    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python analyze_kl_hallucination.py <kl_stats.csv> <kl_mapping.json>")
        print("\nExample:")
        print("  python analyze_kl_hallucination.py layer_stats_pope.csv \\")
        print("         playground/data/eval/pope/answers/llava-v1.5-7b-coco_kl_mapping.json")
        sys.exit(1)

    kl_csv = sys.argv[1]
    mapping_json = sys.argv[2]

    main(kl_csv, mapping_json)
