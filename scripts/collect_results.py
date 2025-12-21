#!/usr/bin/env python3
"""
Collect benchmark results from existing log files or answer directories.
Usage: python scripts/collect_results.py --log-dir ./results
       python scripts/collect_results.py --answers-dir ./playground/data/eval
"""

import os
import re
import json
import argparse
from datetime import datetime
from pathlib import Path


def parse_pope_log(log_content: str) -> dict:
    """Extract POPE metrics from log content."""
    results = {}

    # Find all metric lines: "0.xxx, 0.xxx, 0.xxx, 0.xxx, 0.xxx"
    pattern = r'(\d+\.\d+),\s*(\d+\.\d+),\s*(\d+\.\d+),\s*(\d+\.\d+),\s*(\d+\.\d+)'
    matches = re.findall(pattern, log_content)

    if matches:
        # Take the last match (average across categories)
        f1, acc, prec, rec, yes = matches[-1]
        results = {
            'f1': float(f1),
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'yes_ratio': float(yes)
        }

    # Try to extract average F1
    avg_match = re.search(r'Average F1 score:\s*(\d+\.\d+)', log_content)
    if avg_match:
        results['avg_f1'] = float(avg_match.group(1))

    return results


def parse_chair_log(log_content: str) -> dict:
    """Extract CHAIR metrics from log content."""
    results = {}

    patterns = {
        'CHAIRs': r'CHAIRs\s*:\s*(\d+\.\d+)',
        'CHAIRi': r'CHAIRi\s*:\s*(\d+\.\d+)',
        'Recall': r'Recall\s*:\s*(\d+\.\d+)',
        'Precision': r'Precision\s*:\s*(\d+\.\d+)',
        'F1': r'F1\s*:\s*(\d+\.\d+)',
        'Len': r'Len\s*:\s*(\d+\.\d+)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, log_content)
        if match:
            results[key.lower()] = float(match.group(1))

    return results


def collect_from_logs(log_dir: str) -> dict:
    """Collect results from log files."""
    results = {'pope': {}, 'chair': {}}

    for log_file in Path(log_dir).glob('*.log'):
        content = log_file.read_text()
        name = log_file.stem

        if name.startswith('pope_'):
            # pope_METHOD_DATASET.log
            parts = name.split('_')
            if len(parts) >= 3:
                method = parts[1]
                dataset = parts[2]
                key = f"{method}_{dataset}"
                results['pope'][key] = parse_pope_log(content)

        elif name.startswith('chair_'):
            # chair_METHOD.log
            method = name.replace('chair_', '')
            results['chair'][method] = parse_chair_log(content)

    return results


def format_markdown(results: dict, model_name: str = "Unknown") -> str:
    """Format results as markdown table."""
    lines = [
        f"# Benchmark Results: {model_name}",
        f"",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # POPE table
    if results.get('pope'):
        lines.extend([
            "## POPE Results",
            "",
            "| Method | Dataset | Accuracy | Precision | Recall | F1 | Yes% |",
            "|--------|---------|----------|-----------|--------|-----|------|",
        ])
        for key, metrics in sorted(results['pope'].items()):
            parts = key.split('_')
            method = parts[0] if parts else key
            dataset = parts[1] if len(parts) > 1 else '-'
            lines.append(
                f"| {method} | {dataset} | "
                f"{metrics.get('accuracy', '-'):.3f} | "
                f"{metrics.get('precision', '-'):.3f} | "
                f"{metrics.get('recall', '-'):.3f} | "
                f"{metrics.get('f1', '-'):.3f} | "
                f"{metrics.get('yes_ratio', '-'):.3f} |"
            )
        lines.append("")

    # CHAIR table
    if results.get('chair'):
        lines.extend([
            "## CHAIR Results",
            "",
            "| Method | CHAIRs ↓ | CHAIRi ↓ | Recall | Precision | F1 |",
            "|--------|----------|----------|--------|-----------|-----|",
        ])
        for method, metrics in sorted(results['chair'].items()):
            lines.append(
                f"| {method} | "
                f"{metrics.get('chairs', '-'):.1f} | "
                f"{metrics.get('chairi', '-'):.1f} | "
                f"{metrics.get('recall', '-'):.1f} | "
                f"{metrics.get('precision', '-'):.1f} | "
                f"{metrics.get('f1', '-'):.1f} |"
            )
        lines.append("")

    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Collect benchmark results')
    parser.add_argument('--log-dir', type=str, default='./results',
                        help='Directory containing log files')
    parser.add_argument('--model', type=str, default='Unknown',
                        help='Model name for report')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file (default: stdout)')
    parser.add_argument('--format', type=str, choices=['markdown', 'json'], default='markdown',
                        help='Output format')
    args = parser.parse_args()

    results = collect_from_logs(args.log_dir)

    if args.format == 'json':
        output = json.dumps(results, indent=2)
    else:
        output = format_markdown(results, args.model)

    if args.output:
        Path(args.output).write_text(output)
        print(f"Results saved to {args.output}")
    else:
        print(output)


if __name__ == '__main__':
    main()
