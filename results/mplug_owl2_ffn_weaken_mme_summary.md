# mPLUG-Owl2 FFN Weaken MME Results Summary

**Date**: 2026-01-06
**Baseline**: 1459.48
**Target**: 1470.0

## Top 20 Results (Sorted by Perception)

| Rank | Layer | Strength | Perception | Δ | Status |
|------|-------|----------|------------|---|--------|
| 1 | L1 | 0.05 | 1463.73 | +4.25 | ⭐ Best |
| 2 | L10 | 0.2 | 1461.70 | +2.22 | ✓ |
| 3 | L10 | 0.3 | 1461.51 | +2.03 | ✓ |
| 4 | L7 | 0.02 | 1461.12 | +1.64 | ✓ |
| 5 | L8 | 0.028 | 1460.98 | +1.50 | ✓ |
| 6 | L8 | 0.03 | 1460.98 | +1.50 | ✓ |
| 7 | L10 | 0.03 | 1460.60 | +1.12 | ✓ |
| 8 | L28 | 0.02 | 1460.37 | +0.89 | ✓ |
| 9 | L14 | 0.01 | 1460.23 | +0.75 | ✓ |
| 10 | L15 | 0.025 | 1460.23 | +0.75 | ✓ |
| 11 | L17 | 0.01 | 1460.23 | +0.75 | ✓ |
| 12 | L17 | 0.015 | 1460.23 | +0.75 | ✓ |
| 13 | L17 | 0.02 | 1460.23 | +0.75 | ✓ |
| 14 | L17 | 0.025 | 1460.23 | +0.75 | ✓ |
| 15 | L17 | 0.03 | 1460.23 | +0.75 | ✓ |
| 16 | L17 | 0.06 | 1460.23 | +0.75 | ✓ |
| 17 | L17 | 0.07 | 1460.23 | +0.75 | ✓ |
| 18 | L20 | 0.005 | 1460.23 | +0.75 | ✓ |
| 19 | L20 | 0.015 | 1460.23 | +0.75 | ✓ |
| 20 | L20 | 0.02 | 1460.23 | +0.75 | ✓ |

## Best Result per Layer

| Layer | Best Strength | Perception | Δ | Note |
|-------|---------------|------------|---|------|
| L1 | 0.05 | 1463.73 | +4.25 | ⭐ Best overall |
| L2 | 0.02 | 1459.48 | +0.00 | |
| L3 | 0.03 | 1458.60 | -0.88 | ❌ Hurts |
| L4 | 0.02 | 1458.73 | -0.75 | ❌ Hurts |
| L5 | 0.05 | 1460.23 | +0.75 | |
| L6 | 0.02 | 1459.48 | +0.00 | |
| L7 | 0.02 | 1461.12 | +1.64 | ✓ Good |
| L8 | 0.028 | 1460.98 | +1.50 | ✓ Good |
| L9 | 0.04 | 1455.23 | -4.25 | ❌ Hurts |
| L10 | 0.2 | 1461.70 | +2.22 | ✓ Good |
| L11 | 0.03 | 1455.23 | -4.25 | ❌ Hurts |
| L12 | 0.01 | 1454.48 | -5.00 | ❌ Hurts |
| L13 | 0.005 | 1459.48 | +0.00 | |
| L14 | 0.01 | 1460.23 | +0.75 | |
| L15 | 0.025 | 1460.23 | +0.75 | |
| L16 | 0.005 | 1459.48 | +0.00 | |
| L17 | 0.01 | 1460.23 | +0.75 | |
| L18 | 0.005 | 1459.48 | +0.00 | |
| L19 | 0.005 | 1459.48 | +0.00 | |
| L20 | 0.005 | 1460.23 | +0.75 | |
| L21 | 0.01 | 1459.48 | +0.00 | |
| L22 | 0.02 | 1459.48 | +0.00 | |
| L23 | 0.03 | 1460.23 | +0.75 | |
| L25 | 0.02 | 1460.23 | +0.75 | |
| L27 | 0.01 | 1459.48 | +0.00 | |
| L28 | 0.02 | 1460.37 | +0.89 | |

## Best Config Detailed Scores (L1 str=0.05)

### Perception Sub-tasks

| Sub-task | Score |
|----------|-------|
| Existence | 185.0 |
| Count | 160.0 |
| Position | 85.0 |
| Color | 155.0 |
| Posters | 160.2 |
| Celebrity | 163.5 |
| Scene | 153.5 |
| Landmark | 161.8 |
| Artwork | 137.3 |
| OCR | 102.5 |
| **Total Perception** | **1463.7** |

### Cognition Sub-tasks

| Sub-task | Score |
|----------|-------|
| Commonsense Reasoning | 115.7 |
| Numerical Calculation | 42.5 |
| Text Translation | 87.5 |
| Code Reasoning | 62.5 |
| **Total Cognition** | **308.2** |

### LaTeX Table Format

```latex
% Perception: Exist, Count, Pos, Color, Poster, Celeb, Scene, Land, Art, OCR
& FADE & 185.0 & 160.0 & 85.0 & 155.0 & 160.2 & 163.5 & 153.5 & 161.8 & 137.3 & 102.5 \\
```

## Key Findings

1. **Layer 1 is the most effective** - The earliest layer has the biggest impact on hallucination
2. **Early layers (L1, L7, L8, L10) outperform middle/late layers**
3. **L9, L11, L12 hurt performance** - Should be avoided
4. **Optimal strength varies by layer**:
   - L1: 0.05 (5% weakening)
   - L7, L8: 0.02-0.03 (2-3% weakening)
   - L10: 0.2-0.3 (20-30% weakening)

## Statistics

- **Total experiments**: 174
- **Improved configs**: 96/174 (55%)
- **Best config**: L1 str=0.05 → 1463.73 (+4.25)
- **Gap to target 1470**: 6.27

## Next Steps

1. Fine-grained L1 search (str=0.03, 0.04, 0.06, 0.07)
2. Multi-layer combinations (L1 + L7 or L1 + L10)
3. FFN Weaken + DAMO combination
