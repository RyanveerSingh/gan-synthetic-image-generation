# Results tables

Evaluator classifier accuracy on real test set: **0.9253**

## Image quality and diversity (10,000 generated images, 1,000 per class)

| Model | FID ↓ | Classifier score ↑ | Class acc. ↑ | Precision ↑ | Recall ↑ | Diversity ratio (→1) | NN dist. to train |
|---|---|---|---|---|---|---|---|
| real_reference | 1.13 | 8.40 | 0.925 | 0.881 | 0.873 | 1.000 | 7.15 |
| baseline | 13.80 | 8.05 | 0.915 | 0.882 | 0.645 | 0.931 | 7.92 |
| improved | 9.73 | 8.16 | 0.913 | 0.864 | 0.682 | 0.957 | 7.89 |
| improved_ema | 7.90 | 8.24 | 0.913 | 0.886 | 0.691 | 0.959 | 7.47 |

## Downstream classification (SmallCNN, 2000 steps, mean ± std over 3 seeds, real test set)

| Setting | Real imgs / class | Synthetic source | Accuracy |
|---|---|---|---|
| TRTR (real only) | 6000 | - | 90.46 ± 0.16 % |
| TSTR (synthetic only) | 0 | improved_ema | 86.09 ± 0.18 % |
| TSTR (synthetic only) | 0 | baseline | 86.81 ± 0.13 % |
| Real + synthetic (full) | 6000 | improved_ema | 89.49 ± 0.17 % |
| Low-data real only | 10 | - | 73.64 ± 0.61 % |
| Low-data real only | 50 | - | 81.82 ± 0.36 % |
| Low-data real only | 100 | - | 84.63 ± 0.25 % |
| Low-data real only | 500 | - | 88.45 ± 0.10 % |
| Low-data real + synthetic | 10 | improved_ema | 86.11 ± 0.19 % |
| Low-data real + synthetic | 50 | improved_ema | 86.67 ± 0.18 % |
| Low-data real + synthetic | 100 | improved_ema | 87.21 ± 0.16 % |
| Low-data real + synthetic | 500 | improved_ema | 88.66 ± 0.05 % |
