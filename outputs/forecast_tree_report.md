# Budget scenarios, decision tree & random forest
**Data mode:** Synthetic randomized-holdout demo

## What does a higher or lower budget imply?
These are assumption-based incremental revenue and contribution-profit projections at a fixed channel mix.
Response scales linearly up to observed spend and with a power elasticity above it. The stress scenarios alter
the base revenue estimate, while the bootstrap limits separately propagate uncertainty in the original experiment.
Neither range is a future prediction interval or a guarantee. No optimum or recommended purchase is identified.
Anchor data check: passes basic event-count screen. Sparse anchors do not support actionable budget decisions.

| Budget (INR) | Base extra revenue | Base contribution profit | Stress profit range | Above observed spend? |
|--:|--:|--:|--:|:--|
| 138,750 | 655,835 | 136,701 | 81,610 to 191,791 | No |
| 185,000 | 874,446 | 182,267 | 108,814 to 255,721 | No |
| 231,250 | 1,045,349 | 207,796 | 119,987 to 295,606 | Yes |
| 277,500 | 1,209,501 | 230,490 | 128,892 to 332,088 | Yes |

## Can a decision tree or random forest predict conversion?
Predictive features: pre-treatment channel and customer segment plus randomized ad assignment.
Customer IDs, revenue, ad spend and outcomes are excluded from model inputs. The one-hot encoder
and both bounded tree models fit only the training data; the untouched held-out test set is shared.
Random Forest averages the probabilities of many bootstrapped trees and random feature subsets.
Both models are compared with a training-prior baseline. Conversion is uncommon, so accuracy can be misleading.
ROC-AUC evaluates ranking; average precision focuses on positive outcomes; Brier score measures probability error.

| Model | ROC-AUC ↑ | Average precision ↑ | Brier ↓ | Accuracy at 0.5 |
|---|---:|---:|---:|---:|
| Prior-only baseline | 0.5000 | 0.0616 | 0.05781 | 93.840% |
| Decision tree | 0.5938 | 0.0788 | 0.05743 | 93.840% |
| Random forest | 0.5981 | 0.0802 | 0.05741 | 93.840% |

Train size: 45,000; test size: 15,000.
Accuracy does not establish predictive utility. Neither classifier can replace the randomized treatment-effect estimate.
Consult the exported feature importances and segment probability comparisons as model diagnostics, not causal benefit scores.

## Practical next step
Choose a manageable new budget test using business constraints; randomize at each spend level and record marginal costs,
audience mix, repeat purchases, margins and experiment overlap. A time series of real campaigns would be needed for a validated temporal forecast.
Use a new out-of-time test before deploying the conversion classifier. This tool never places ads or changes campaign budgets.
