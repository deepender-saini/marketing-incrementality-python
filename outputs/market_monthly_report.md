# Monthly product-market unit sales planning
**Data mode:** Synthetic sanitary-pad SKU demo

Target: observed monthly units sold one month ahead, capped by planned sellable stock; not latent unconstrained demand.
Model selected by validation MAE only: **Linear Regression**. Every model uses the same chronological holdout rows.

| Model | Test MAE (units) ↓ | RMSE ↓ | WAPE ↓ | Top-product hit rate ↑ |
|---|---:|---:|---:|---:|
| CatBoost | 22.26 | 30.49 | 4.11% | 97.22% |
| Linear Regression | 23.06 | 30.41 | 4.25% | 97.22% |
| Random Forest | 24.38 | 33.95 | 4.50% | 94.44% |
| Trailing 3-month mean | 29.90 | 43.60 | 5.52% | 94.44% |
| Decision Tree | 32.55 | 46.18 | 6.00% | 94.44% |
| Seasonal naive | 43.28 | 60.42 | 7.98% | 97.22% |

## Candidate plans for the next month
Rank in-range candidate scenarios by predicted MONTHLY UNITS SOLD, one top candidate per region/SKU. Contribution after advertising is secondary; ties break by contribution.
Ranges screen individual variables, not whether a joint price/promo/ad combination was previously observed.

| Area | Product | List price | Discount | Monthly ad spend | Predicted units | Secondary contribution after ads |
|---|---|---:|---:|---:|---:|---:|
| Rohini | Regular 8-pack | ₹72.97 | 10% | ₹15,000 | 817.0 | ₹2,707 |
| Ghaziabad | Regular 8-pack | ₹72.98 | 10% | ₹15,000 | 807.5 | ₹2,508 |
| Gurugram | Regular 8-pack | ₹73.23 | 15% | ₹15,000 | 799.9 | ₹-405 |
| Noida | Regular 8-pack | ₹72.97 | 15% | ₹15,000 | 798.4 | ₹-610 |
| Gurugram | XL 12-pack | ₹128.07 | 15% | ₹15,000 | 723.1 | ₹9,483 |
| Rohini | XL 12-pack | ₹130.02 | 10% | ₹15,000 | 709.3 | ₹14,803 |
| Noida | XL 12-pack | ₹125.62 | 5% | ₹12,500 | 688.0 | ₹18,005 |
| Faridabad | Regular 8-pack | ₹73.62 | 10% | ₹7,500 | 658.0 | ₹7,146 |

## Guardrails
Use inventory, replenishment, margin and budget constraints before choosing a pilot.
Alternative scenarios share audience/capacity and are not additive. The panel does not identify causal pricing or advertising effects.
A stockout censors latent demand; this forecast concerns sellable units. Inputs must be planned/known before the target month, not final realized stock or ad spend.
No personal data or raw business input is exported. Deployment requires source validation, future out-of-time tests and new controlled pricing/advertising experiments.
Rolling one-step evaluation uses earlier observed monthly actuals, not future targets. It is not a validated recursive multi-month forecast. No live purchase or ad spend is performed.
