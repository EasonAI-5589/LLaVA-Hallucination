# 13B FADE Grid Search Results Summary

## Greedy Baseline
- Random: Acc 88.3, F1 89.0 | Popular: Acc 85.1, F1 86.3 | Adversarial: Acc 79.1, F1 81.8
- **Avg F1: 85.70%**

## Best FADE Configs (Top 10)

| Rank | Layer | α | Avg F1 | Δ vs Greedy |
|------|-------|---|--------|-------------|
| 1 | L34 | 0.5 | 86.15% | +0.45% |
| 2 | L22 | 0.7 | 86.12% | +0.42% |
| 3 | L34 | 0.7 | 86.11% | +0.41% |
| 4 | L32 | 0.6 | 86.10% | +0.40% |
| 5 | L21 | 0.8 | 86.06% | +0.36% |
| 6 | L34 | 0.4 | 86.05% | +0.35% |
| 7 | L21 | 0.6 | 86.04% | +0.34% |
| 8 | L28 | 0.6 | 86.04% | +0.34% |
| 9 | L28 | 0.7 | 86.03% | +0.33% |
| 10 | L22 | 0.5 | 86.02% | +0.32% |

## Best Config Per-Category (L34, α=0.5)
- Random: Acc 88.5, F1 89.1 | Popular: Acc 85.7, F1 86.8 | Adversarial: Acc 79.7, F1 82.2
- **Avg F1: 86.05%** (+0.35% vs greedy)

## Anomalous Configs
- L18 s=0.4: 62.29% (collapsed)
- L25 s=0.6: 81.31% (significant degradation)
- L27 s=0.6: 85.76% (slightly above greedy but worst among L20-L36)

## Key Findings
1. L18 does NOT work for 13B (all L18 configs < greedy except s=0.3 barely)
2. Optimal layers: L22, L34, L28, L32 (mid-to-late layers)
3. α∈[0.4, 0.8] all work; sweet spot around 0.5-0.7
4. 30+ out of 43 configs beat greedy baseline
5. Improvement magnitude (+0.35-0.45%) consistent with 7B (+0.44%)

## Comparison Methods (Running)
- VCD: In progress
- DAMO: Queued
- PAI: Queued  
- VISTA: Queued
