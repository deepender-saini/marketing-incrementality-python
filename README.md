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
