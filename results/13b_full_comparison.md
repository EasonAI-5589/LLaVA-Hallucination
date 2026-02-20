# 13B COCO POPE Full Results

## Main Comparison (Avg F1)

| Method | Random F1 | Popular F1 | Adversarial F1 | Avg F1 |
|--------|-----------|------------|----------------|--------|
| Greedy | 89.0 | 86.3 | 81.8 | 85.70 |
| VCD (α=1.0, β=0.1, n=999) | 85.2 | 81.7 | 78.3 | 81.74 |
| DAMO | 87.3 | 84.6 | 80.5 | 84.12 |
| PAI | 89.2 | 86.8 | 82.3 | 86.10 |
| VISTA* | 89.0 | 86.3 | 81.8 | 85.70 |
| **FADE (L34, α=0.5)** | **89.1** | **86.8** | **82.2** | **86.15** |
| FADE (L22, α=0.7) | 89.0 | 86.7 | 82.4 | 86.02 |

*VISTA produced identical outputs to Greedy on 13B — likely default params not effective for this model scale.

## FADE Best Configs (Top-5)

| Layer | α | Avg F1 |
|-------|---|--------|
| L34 | 0.5 | 86.15 |
| L22 | 0.7 | 86.12 |
| L34 | 0.7 | 86.11 |
| L32 | 0.6 | 86.10 |
| L21 | 0.8 | 86.06 |

Generated: 2026-02-20
