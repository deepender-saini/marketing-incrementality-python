# Marketing Incrementality & Advertising ROI | Python

**Business question:** Did an ad campaign generate additional business, or did it receive credit for sales that would have happened anyway?

This independent AI-assisted portfolio case studies a randomized advertising holdout experiment using **60,000 explicitly synthetic customers** across Search, Social and Display. It is an educational simulation, not real campaign performance, financial advice, or an ad-buying recommendation.

## Hypothetical company brief: questions and decisions

Imagine an e-commerce business deciding whether its advertising creates incremental value. This is a simulated case, not a real client engagement.

| Management's question | Python analysis | Business decision |
|---|---|---|
| How many sales would occur without advertisements? | Randomized holdout and stratified counterfactual estimation | Credit only incremental orders and revenue to ads. |
| Is the campaign profitable after costs? | Incremental contribution profit, ROI, bootstrap intervals and margin sensitivity | Test whether returns clear the business's finance-approved margin hurdle. |
| Which channel should receive additional budget? | Channel-level incremental ROI and 95% intervals | Test controlled scale-ups on Search and Social; retest Display before cutting spend. |
| Can we apply this to our own business? | Validated local CSV input and sample-size planning | Design a randomized holdout, upload the local CSV, and review aggregate results before making decisions. |

### Visual case study

![Visual business case study](outputs/marketing_case_study.png)

Run `python case_study_graphics.py` after the default synthetic demonstration to regenerate the graphic from its results CSV. This static graphic describes the default synthetic case, not arbitrary custom runs.

## Results (reproducible, seed 2026)

The experiment assigns 30,000 customers to advertising and 30,000 to a non-ad holdout. Randomization is balanced within channel × new/returning customer segment.

| Metric | Simulated result |
|---|---:|
| Conversion rate – ad / holdout | 6.73% / 5.59% |
| Conversion lift | +1.14 percentage points (+20.45% relative) |
| Additional orders | 343 |
| Incremental revenue | ₹874,446 |
| Ad spend | ₹185,000 |
| Incremental ROAS | 4.73× |
| Naive treated-revenue ROAS | 28.50× |
| Incremental profit after spend at 42% contribution margin | ₹182,267 |
| Marketing ROI | 98.52% (95% bootstrap CI: 24.90%–171.32%) |

| Channel | Extra orders | Incremental revenue | Spend | Incremental ROAS | Incremental profit | ROI | Statistical evidence of profit |
|---|---:|---:|---:|---:|---:|---:|---|
| Search | 203 | ₹484,029 | ₹90,000 | 5.38× | ₹113,292 | 125.88% | positive |
| Social | 125 | ₹355,727 | ₹50,000 | 7.11× | ₹99,405 | 198.81% | positive |
| Display | 15 | ₹34,690 | ₹45,000 | 0.77× | –₹30,430 | –67.62% | inconclusive |

The point estimates show that Social generates the highest ROI, while Search contributes the largest absolute incremental profit. Display looks unprofitable on the point estimate but its 95% interval crosses zero: the experiment does not establish a reliable negative effect. Compare intervals and validate budget changes with follow-up tests; these are not estimates of actual platform performance.

![Marketing incrementality dashboard](outputs/incrementality_dashboard.png)

## Extension — budget scenarios, Decision Tree & Random Forest

The second stage answers two different management questions: **What might happen if the advertising budget changes?** and **Which customer groups does a conversion model predict are more likely to purchase?** It extends the original randomized experiment without treating simulation, machine-learning predictions or scenario assumptions as observed business results.

![Budget forecast and model comparison](outputs/forecast_tree_dashboard.png)

### 1. Budget scenario forecast (what-if planning)

The default business case holds the observed Search/Social/Display budget mix constant. The observed experimental spend of ₹185,000 and incremental revenue of ₹874,446 anchor the calculation. For a proposed budget B:

- Compute the budget multiple: B / 185,000.
- Scale incremental revenue linearly for lower/equal budgets. For higher budgets, multiply the anchor by the budget multiple raised to an **assumed elasticity of 0.8**. Values below 1 describe diminishing average returns. This exponent is a scenario input, not learned from historical spend levels.
- Stress modeled revenue by ±20% for conservative and optimistic business assumptions. Convert revenue to contribution profit: revenue × margin − budget.
- Separately propagate the original randomized experiment's 95% bootstrap revenue limits through the base scenario. These conditional limits reflect uncertainty in the anchor only; they do not quantify new-period or model-assumption risk.

At the default illustrative 42% contribution margin, the reproducible synthetic example yields:

| Proposed spend | Base incremental revenue | Base contribution profit | Base ROI | Conservative–optimistic profit |
|--:|--:|--:|--:|--:|
| ₹138,750 | ₹655,835 | ₹136,701 | 98.52% | ₹81,610–₹191,791 |
| ₹185,000 | ₹874,446 | ₹182,267 | 98.52% | ₹108,814–₹255,721 |
| ₹231,250 | ₹1,045,349 | ₹207,796 | 89.86% | ₹119,987–₹295,606 |
| ₹277,500 | ₹1,209,501 | ₹230,490 | 83.06% | ₹128,892–₹332,088 |

A 25% budget increase under these assumptions raises absolute profit but reduces ROI. That is a trade-off to test, not a spending recommendation. The model refuses budgets above 3× observed spend and labels all above-anchor budgets as extrapolation. The tool also flags sparse experimental anchors. This is a scenario projection, not a fitted time-series forecast or budget optimization. Actual response to spend and saturation will need additional randomized spend-level experiments.

### 2. Decision Tree and Random Forest (conversion prediction)

The code uses a stratified 75/25 training/test split of the 60,000 synthetic observations (45,000 training, 15,000 held-out test). One-hot encoding is learned exclusively on the training data. Inputs are channel eligibility, pre-treatment customer segment and randomized ad assignment. **Customer ID, order revenue, ad spend and the conversion outcome are excluded from the model inputs.** Outcome is the binary supervised-learning target only.

A **DecisionTreeClassifier** uses a sequence of if/then splits to reduce impurity in purchase outcomes; the default max depth is 3 and each leaf contains at least 2% of training rows to constrain overfitting. **RandomForestClassifier** averages probability predictions of 200 bounded trees with bootstrapped training samples and random feature subsets (same input features and held-out split). No tuning or model selection is conducted using the test results. A prior-only baseline predicts the conversion rate from the training set for every customer.

| Held-out model | ROC-AUC ↑ | Average precision ↑ | Brier score ↓ | Accuracy at 0.5 |
|---|---:|---:|---:|---:|
| Prior-only baseline | 0.5000 | 0.0616 | 0.05781 | 93.84% |
| Decision Tree | 0.5938 | 0.0788 | 0.05743 | 93.84% |
| Random Forest | 0.5981 | 0.0802 | 0.05741 | 93.84% |

ROC-AUC is the ability to rank a buyer over a nonbuyer (0.5 means random ranking); average precision measures positive-class ranking, and Brier score measures probability error. Because the test conversion rate is 6.16%, the 93.84% accuracy of all three classifiers at a 0.5 cut-off is misleading: they predict no orders at that threshold. The forest is only slightly better than the single tree on this synthetic holdout, and the feature set contains little individualized information. Do not deploy or claim a large predictive gain. Test on future real data, tune on training/validation data, calibrate probabilities and choose any decision threshold based on business economics.

![Decision tree learned from synthetic data](outputs/conversion_decision_tree.png)

Exported model diagnostics show feature-group impurity importance and predicted probabilities for the same segment under an assigned-ad and no-ad flag. Those are **predictive comparisons**, not a reliable measure that a particular customer bought because of an ad. The randomized experiment remains the evidence for incremental revenue. A forest uses more trees but does not magically create information that was absent from the features.

### 3. Run and customize

After installing requirements, run the default synthetic demo:

```bash
python forecast_tree.py
```

Run a scenario with a local experiment CSV. Use a new private output folder for each campaign.

```bash
python forecast_tree.py --input private_data/campaign_holdout.csv --output business_outputs \
    --budget 185000 --budget 231250 --margin 0.42 --elasticity 0.8 --stress 0.20 \
    --max-depth 3 --n-estimators 200 --replicates 1200
```

No ads are purchased, no individual customer output is written and the source CSV stays local. The sparse-class guard reports when a valid held-out model cannot be trained. Outputs: budget scenario table, model metrics, aggregated feature importance, illustrative channel-segment probabilities, summary dashboard, tree chart and an automatically generated decision report. The extension includes seven new tests; all 17 repository unit tests passed locally, as did full synthetic and local business-input smoke tests.

## Python technical walkthrough

1. **Generate a synthetic randomized experiment:** NumPy's seeded random generator creates separate Search, Social, Display eligibility strata, each with new and returning customer segments. Within each segment, half the eligible customers are randomly assigned ads and half held out. Conversion probabilities, order value and ad cost assumptions are explicit in `marketing.py`.
2. **Validate data:** Pandas checks the data schema, unique customer IDs, binary treatment/conversion, nonnegative spend and sales, zero ad spend in holdout, nonconverter revenue and presence of both arms in every stratum.
3. **Estimate the counterfactual:** Group by channel × segment. Multiply each stratum's control-group expected revenue per eligible customer by its treated count; sum across strata. This avoids attributing baseline sales to advertising. The experiment estimates intention-to-treat (assigned ads, not necessarily actual impressions or clicks).
4. **Calculate business KPIs:**

   ```
   counterfactual_revenue = Σ(n_treatment × mean_control_revenue)
   incremental_revenue   = treatment_revenue - counterfactual_revenue
   incremental_orders    = treatment_orders - Σ(n_treatment × mean_control_conversion)
   incremental_ROAS      = incremental_revenue / ad_spend
   incremental_profit    = contribution_margin × incremental_revenue - ad_spend
   marketing_ROI         = incremental_profit / ad_spend
   break_even_margin     = ad_spend / incremental_revenue
   ```

5. **Measure uncertainty:** Resample customers independently within each randomized arm and stratum 1,200 times with a fixed seed (nonparametric stratified bootstrap). Export 2.5th and 97.5th percentile intervals for incremental orders, revenue, profit and ROI. Classify the profit estimate as positive, negative or inconclusive according to whether the interval excludes zero. A Fisher exact test on the pooled binary outcomes is also provided as an illustrative balance-preserving conversion significance test; channel tests receive Holm correction for multiple comparisons. The bootstrap—not the conversion test—evaluates financial uncertainty.
6. **Sensitivity analysis:** Recalculate incremental profit under 30%, 42%, and 55% contribution margin. Overall ROI ranges from 41.80% (30% margin) to 159.97% (55% margin).
7. **Communicate results:** Matplotlib dashboard compares naive gross treated-revenue ROAS with incremental ROAS and shows 95% ROI intervals. CSV outputs are designed for further reporting in Power BI, Excel or Python.

## Why advertising matters

In the synthetic experiment, total revenue among ad-assigned customers is not the same thing as revenue generated by the ad. The holdout identifies the baseline those customers might have generated without advertising. Incremental profit then accounts for product margin and ad spend. It is a materially different decision from simply reporting clicks or attributed sales. Advertising may create profitable demand, but it can also spend money on people who would have purchased anyway.

## Repository

- `marketing.py` — simulation, validation, stratified estimation, bootstrap, statistical tests, sensitivity and dashboard
- `test_marketing.py` — ten unit tests covering reproducibility, balance, formulas, unbalanced arm scaling, data validation, Holm correction, sparse-data guard, sample-size planning, decision report and reconciliation
- `forecast_tree.py` — assumption-based budget forecast, leakage-safe Decision Tree and Random Forest comparison, model diagnostics and charts
- `test_forecast_tree.py` — seven additional tests covering forecast arithmetic, limiting assumptions, split/reproducibility, sparse outcomes and graphics
- `outputs/budget_forecast.csv`, `outputs/forecast_tree_report.md` — scenario and model decision report
- `outputs/conversion_model_metrics.csv`, `outputs/conversion_model_importance.csv`, `outputs/conversion_segment_probabilities.csv` — held-out evaluation and aggregated model diagnostics
- `outputs/forecast_tree_dashboard.png`, `outputs/conversion_decision_tree.png` — new forecast and model visuals
- `requirements.txt` — dependencies
- `outputs/incrementality_results.csv` — reproducible aggregate estimates and uncertainty
- `outputs/randomization_balance.csv` — group counts
- `outputs/margin_sensitivity.csv` — profit under alternative margins
- `outputs/incrementality_dashboard.png` — visual results
- `examples/experiment_template.csv` — small synthetic schema example (not suitable for decisions)
- `outputs/business_decision_report.md` — automated business recommendations and sample-size plan
- `outputs/synthetic_experiment.csv` — full 60,000-row data generated by the CLI and included in the downloadable project ZIP, rather than committed to GitHub

## Reproduce locally

Python 3.12 was used for verification.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python marketing.py
python forecast_tree.py
python -m unittest -v
```

Use `python marketing.py --n-per-channel 40000 --margin 0.35 --replicates 2000` to run alternative scenarios. Each channel count must be a multiple of four. Results reflect the specified simulation assumptions and seed.

## Use this with an actual business

The same pipeline accepts a local randomized-experiment CSV, so the project is reusable beyond the synthetic example:

```bash
python marketing.py --input private_data/campaign_holdout.csv --margin 0.42 \
    --baseline-cvr 0.05 --mde-pp 1.0 --replicates 2000 --output business_outputs
```

The CSV must include one row per independently assigned eligible customer: `customer_id` (pseudonymous unique ID), `channel` (mutually exclusive eligibility stratum), `segment` (pre-treatment segment), `assigned_ad` (1=ad assignment, 0=holdout), `converted` (0/1 during same observation window), `revenue_inr` (gross revenue per customer, 0 if no conversion), and `ad_spend_inr` (allocated observed campaign spend; 0 in holdout). Use comparable observation periods, randomized assignment and finance-approved cost/margin. For real data use an anonymized ID; do not commit customer data. The tool writes aggregate outputs and a decision report; it does not copy the raw input. Keep private data local, and do not treat an observational dataset as randomized.

The generated business report distinguishes positive, negative and inconclusive profit evidence. A basic sparse-event screen prevents a tiny experiment with degenerate bootstrap intervals from being marked a reliable winner/loser; it is not a substitute for study sizing. It also estimates the equal-arm sample size for a future conversion experiment. At 5% baseline conversion and 1 percentage-point minimum detectable lift, 80% power and 5% two-sided alpha, the approximate requirement is **8,158 customers per arm**. This does not guarantee profit precision; adjust for multiple tests, clustering, attrition and experiment design.

## Limitations & next steps

Random assignment, no cross-channel spillovers, no treatment noncompliance, stable outcomes and fixed unit costs are simulation assumptions. Real ad exposure, attribution windows, products, returns, refunds, taxes and margins require audited data. The experiment uses randomized eligible customers rather than clicks/impressions, so CTR and CPC are deliberately not fabricated. Future budget decisions need marginal response curves, saturation and controlled experiments with spend levels; this experiment alone does not identify an optimal budget. The reported revenue is gross sales and profit is modeled contribution profit, not accounting net income. The 42% contribution margin is illustrative, not a real business parameter.
