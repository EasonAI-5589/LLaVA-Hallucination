#!/usr/bin/env python3
"""
Analyze logits-based KL divergence differences between correct and hallucination samples
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import sys

def load_data(kl_csv_path, mapping_json_path):
    """Load logits-based KL stats and sample mappings"""
    # Load logits KL divergence data
    df_kl = pd.read_csv(kl_csv_path,
                        header=None,
                        names=['step', 'layer', 'kl_mean', 'kl_std', 'kl_max', 'entropy_mean', 'confidence_mean'])

    # Convert all numeric columns
    numeric_cols = ['step', 'layer', 'kl_mean', 'kl_std', 'kl_max', 'entropy_mean', 'confidence_mean']
    for col in numeric_cols:
        df_kl[col] = pd.to_numeric(df_kl[col], errors='coerce')

    # Remove any rows with NaN
    df_kl = df_kl.dropna(subset=['step', 'layer', 'kl_mean'])
    df_kl['step'] = df_kl['step'].astype(int)
    df_kl['layer'] = df_kl['layer'].astype(int)

    # Load sample mapping
    with open(mapping_json_path, 'r') as f:
        mappings = json.load(f)

    return df_kl, mappings


def analyze_kl_by_correctness(df_kl, mappings):
    """Analyze logits KL divergence patterns for correct vs incorrect samples"""
    # Separate correct and incorrect samples
    correct_steps = [m['kl_step'] for m in mappings if m.get('is_correct', False) and m.get('kl_step') is not None]
    incorrect_steps = [m['kl_step'] for m in mappings if not m.get('is_correct', True) and m.get('kl_step') is not None]

    print(f"Correct samples: {len(correct_steps)}")
    print(f"Incorrect samples (hallucinations): {len(incorrect_steps)}")

    # Filter KL data
    df_correct = df_kl[df_kl['step'].isin(correct_steps)]
    df_incorrect = df_kl[df_kl['step'].isin(incorrect_steps)]

    return df_correct, df_incorrect


def compute_statistics(df_correct, df_incorrect):
    """Compute statistical measures"""
    print("\n" + "="*80)
    print("Statistical Analysis - Logits-based KL Divergence")
    print("="*80)

    from scipy import stats

    # Analyze KL mean
    print("\n### Layer-wise Logits KL Divergence (mean ± std):")
    print(f"{'Layer':<8} {'Correct':>20} {'Incorrect':>20} {'Difference':>15} {'p-value':>10}")
    print("-" * 80)

    results = []
    for layer in sorted(df_correct['layer'].unique()):
        kl_correct = df_correct[df_correct['layer'] == layer]['kl_mean'].values
        kl_incorrect = df_incorrect[df_incorrect['layer'] == layer]['kl_mean'].values

        if len(kl_correct) > 0 and len(kl_incorrect) > 0:
            mean_c = np.mean(kl_correct)
            std_c = np.std(kl_correct)
            mean_i = np.mean(kl_incorrect)
            std_i = np.std(kl_incorrect)
            diff = mean_i - mean_c

            t_stat, p_value = stats.ttest_ind(kl_correct, kl_incorrect)

            print(f"{layer:<8} {mean_c:>8.4f} ± {std_c:<8.4f} {mean_i:>8.4f} ± {std_i:<8.4f} {diff:>14.4f} {p_value:>13.4e}")

            results.append({
                'layer': layer,
                'correct_mean': mean_c,
                'correct_std': std_c,
                'incorrect_mean': mean_i,
                'incorrect_std': std_i,
                'diff': diff,
                'p_value': p_value
            })

    # Entropy analysis
    print("\n### Layer-wise Entropy (mean ± std):")
    print(f"{'Layer':<8} {'Correct':>20} {'Incorrect':>20} {'Difference':>15}")
    print("-" * 75)

    for layer in sorted(df_correct['layer'].unique()):
        ent_c = df_correct[df_correct['layer'] == layer]['entropy_mean'].values
        ent_i = df_incorrect[df_incorrect['layer'] == layer]['entropy_mean'].values

        if len(ent_c) > 0 and len(ent_i) > 0:
            print(f"{layer:<8} {np.mean(ent_c):>8.4f} ± {np.std(ent_c):<8.4f} "
                  f"{np.mean(ent_i):>8.4f} ± {np.std(ent_i):<8.4f} "
                  f"{np.mean(ent_i) - np.mean(ent_c):>14.4f}")

    # Confidence analysis
    print("\n### Layer-wise Confidence/Max Probability (mean ± std):")
    print(f"{'Layer':<8} {'Correct':>20} {'Incorrect':>20} {'Difference':>15}")
    print("-" * 75)

    for layer in sorted(df_correct['layer'].unique()):
        conf_c = df_correct[df_correct['layer'] == layer]['confidence_mean'].values
        conf_i = df_incorrect[df_incorrect['layer'] == layer]['confidence_mean'].values

        if len(conf_c) > 0 and len(conf_i) > 0:
            print(f"{layer:<8} {np.mean(conf_c):>8.4f} ± {np.std(conf_c):<8.4f} "
                  f"{np.mean(conf_i):>8.4f} ± {np.std(conf_i):<8.4f} "
                  f"{np.mean(conf_i) - np.mean(conf_c):>14.4f}")

    # Find discriminative layers
    print("\n" + "="*80)
    print("Most Discriminative Layers (p < 0.05)")
    print("="*80)

    results_df = pd.DataFrame(results)
    significant = results_df[results_df['p_value'] < 0.05].copy()
    if len(significant) > 0:
        significant['abs_diff'] = significant['diff'].abs()
        significant = significant.sort_values('abs_diff', ascending=False)

        print(f"\n{len(significant)} layers show significant differences:")
        for _, row in significant.head(10).iterrows():
            direction = "↑" if row['diff'] > 0 else "↓"
            print(f"  Layer {int(row['layer']):2d}: {direction} {abs(row['diff']):7.4f} (p={row['p_value']:.4e})")
    else:
        print("No statistically significant differences found")

    return results_df


def create_visualizations(df_correct, df_incorrect, results_df, output_path='kl_logits_hallucination_analysis.png'):
    """Create comprehensive visualizations for logits-based KL"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Layer-wise logits KL divergence comparison
    ax1 = axes[0, 0]
    layer_correct = df_correct.groupby('layer')['kl_mean'].mean()
    layer_incorrect = df_incorrect.groupby('layer')['kl_mean'].mean()

    x = layer_correct.index
    width = 0.35
    ax1.bar(x - width/2, layer_correct.values, width, label='Correct', alpha=0.8, color='green')
    ax1.bar(x + width/2, layer_incorrect.values, width, label='Hallucination', alpha=0.8, color='red')
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Mean Logits KL Divergence')
    ax1.set_title('Logits-based KL Divergence: Correct vs Hallucination')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. KL difference plot
    ax2 = axes[0, 1]
    if 'diff' in results_df.columns and len(results_df) > 0:
        colors = ['red' if d > 0 else 'green' for d in results_df['diff']]
        ax2.bar(results_df['layer'], results_df['diff'], color=colors, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Layer')
        ax2.set_ylabel('Logits KL Difference (Hallucination - Correct)')
        ax2.set_title('Logits KL Divergence Difference by Layer')
        ax2.grid(True, alpha=0.3)

    # 3. Entropy comparison
    ax3 = axes[0, 2]
    entropy_correct = df_correct.groupby('layer')['entropy_mean'].mean()
    entropy_incorrect = df_incorrect.groupby('layer')['entropy_mean'].mean()

    ax3.plot(entropy_correct.index, entropy_correct.values, marker='o',
             label='Correct', color='green', linewidth=2)
    ax3.plot(entropy_incorrect.index, entropy_incorrect.values, marker='s',
             label='Hallucination', color='red', linewidth=2)
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('Mean Entropy')
    ax3.set_title('Entropy by Layer')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Confidence comparison
    ax4 = axes[1, 0]
    conf_correct = df_correct.groupby('layer')['confidence_mean'].mean()
    conf_incorrect = df_incorrect.groupby('layer')['confidence_mean'].mean()

    ax4.plot(conf_correct.index, conf_correct.values, marker='o',
             label='Correct', color='green', linewidth=2)
    ax4.plot(conf_incorrect.index, conf_incorrect.values, marker='s',
             label='Hallucination', color='red', linewidth=2)
    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Mean Confidence (Max Prob)')
    ax4.set_title('Prediction Confidence by Layer')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Statistical significance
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

    # 6. KL std comparison (uncertainty)
    ax6 = axes[1, 2]
    std_correct = df_correct.groupby('layer')['kl_std'].mean()
    std_incorrect = df_incorrect.groupby('layer')['kl_std'].mean()

    ax6.plot(std_correct.index, std_correct.values, marker='o',
             label='Correct', color='green', linewidth=2)
    ax6.plot(std_incorrect.index, std_incorrect.values, marker='s',
             label='Hallucination', color='red', linewidth=2)
    ax6.set_xlabel('Layer')
    ax6.set_ylabel('Mean KL Std Dev')
    ax6.set_title('Logits KL Uncertainty by Layer')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")


def generate_report(df_correct, df_incorrect, results_df, mappings):
    """Generate text report"""
    print("\n" + "="*80)
    print("LOGITS-BASED KL DIVERGENCE - HALLUCINATION DETECTION SUMMARY")
    print("="*80)

    total_correct = sum(1 for m in mappings if m.get('is_correct', False))
    total_incorrect = sum(1 for m in mappings if not m.get('is_correct', True))
    total = len(mappings)

    print(f"\nDataset Statistics:")
    print(f"  Total samples: {total}")
    print(f"  Correct predictions: {total_correct} ({100*total_correct/total:.1f}%)")
    print(f"  Incorrect predictions (hallucinations): {total_incorrect} ({100*total_incorrect/total:.1f}%)")

    # Overall logits KL divergence
    overall_kl_correct = df_correct['kl_mean'].mean()
    overall_kl_incorrect = df_incorrect['kl_mean'].mean()
    overall_diff = overall_kl_incorrect - overall_kl_correct

    print(f"\nOverall Logits KL Divergence:")
    print(f"  Correct samples: {overall_kl_correct:.4f} (±{df_correct['kl_mean'].std():.4f})")
    print(f"  Hallucination samples: {overall_kl_incorrect:.4f} (±{df_incorrect['kl_mean'].std():.4f})")
    print(f"  Difference: {overall_diff:.4f} ({'+' if overall_diff > 0 else ''}{100*overall_diff/overall_kl_correct:.1f}%)")

    if overall_diff > 0:
        print("\n  → Hallucinations show HIGHER logits KL divergence")
    else:
        print("\n  → Hallucinations show LOWER logits KL divergence")

    # Entropy
    overall_ent_correct = df_correct['entropy_mean'].mean()
    overall_ent_incorrect = df_incorrect['entropy_mean'].mean()
    print(f"\nOverall Entropy:")
    print(f"  Correct: {overall_ent_correct:.4f}, Incorrect: {overall_ent_incorrect:.4f}, "
          f"Diff: {overall_ent_incorrect - overall_ent_correct:.4f}")

    # Confidence
    overall_conf_correct = df_correct['confidence_mean'].mean()
    overall_conf_incorrect = df_incorrect['confidence_mean'].mean()
    print(f"\nOverall Confidence:")
    print(f"  Correct: {overall_conf_correct:.4f}, Incorrect: {overall_conf_incorrect:.4f}, "
          f"Diff: {overall_conf_incorrect - overall_conf_correct:.4f}")

    # Find best discriminative layers
    if len(results_df) > 0 and 'p_value' in results_df.columns:
        significant = results_df[results_df['p_value'] < 0.01].copy()
        if len(significant) > 0:
            significant['abs_diff'] = significant['diff'].abs()
            best_layer = significant.loc[significant['abs_diff'].idxmax()]

            print(f"\nBest Discriminative Layer (Logits KL):")
            print(f"  Layer {int(best_layer['layer'])}")
            print(f"  Correct KL: {best_layer['correct_mean']:.4f}")
            print(f"  Hallucination KL: {best_layer['incorrect_mean']:.4f}")
            print(f"  Difference: {best_layer['diff']:.4f}")
            print(f"  p-value: {best_layer['p_value']:.4e}")

    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    if len(results_df) > 0:
        sig_count = sum(results_df['p_value'] < 0.05)
        if sig_count > 5:
            print(f"\n✓ Found {sig_count} layers with significant logits KL differences")
            print("  → Logits-based KL shows strong discriminative power")
        elif sig_count > 0:
            print(f"\n⚠ Found {sig_count} layers with significant differences")
            print("  → Logits KL provides moderate signals")
        else:
            print("\n✗ No statistically significant differences found")


def main(kl_csv_path, mapping_json_path):
    """Main analysis pipeline"""
    print("Loading logits-based KL data...")
    df_kl, mappings = load_data(kl_csv_path, mapping_json_path)

    print(f"Loaded {len(df_kl)} logits KL measurements for {len(mappings)} samples")

    df_correct, df_incorrect = analyze_kl_by_correctness(df_kl, mappings)

    if len(df_correct) == 0 or len(df_incorrect) == 0:
        print("Error: Need both correct and incorrect samples for comparison")
        return

    results_df = compute_statistics(df_correct, df_incorrect)
    create_visualizations(df_correct, df_incorrect, results_df)
    generate_report(df_correct, df_incorrect, results_df, mappings)

    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python analyze_kl_hallucination_logits.py <logits_kl_stats.csv> <kl_mapping.json>")
        print("\nExample:")
        print("  python analyze_kl_hallucination_logits.py layer_stats_pope_logits_kl.csv \\")
        print("         playground/data/eval/pope/answers/llava-v1.5-7b-coco_kl_mapping.json")
        sys.exit(1)

    kl_csv = sys.argv[1]
    mapping_json = sys.argv[2]

    main(kl_csv, mapping_json)
