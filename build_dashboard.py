"""Build the offline portfolio dashboard from the repository's synthetic CSVs."""
from pathlib import Path
import csv, hashlib, json, math

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
TEMPLATE=ROOT/"dashboard_template.html"
FILES={
    "history":"synthetic_market_monthly.csv",
    "predictions":"market_monthly_holdout_predictions.csv",
    "scenarios":"market_monthly_scenario_plans.csv",
    "monthly_models":"market_monthly_model_metrics.csv",
    "ads":"incrementality_results.csv",
    "budgets":"budget_forecast.csv",
    "conversion_models":"conversion_model_metrics.csv",
}
FIELDS={
    "history":"month region product units_sold planned_stock_units",
    "predictions":"month region product units_sold planned_stock_units predicted_units_sold model",
    "scenarios":"month region product list_price_inr discount_pct competitor_price_inr ad_spend_inr planned_stock_units unit_cost_inr effective_price_inr predicted_units_sold predicted_revenue_inr predicted_contribution_after_ads_inr model outside_observed_univariate_range stock_capacity_utilization",
    "monthly_models":"model split months rows start_month end_month mae_units rmse_units wape top_product_hit_rate average_top_product_regret_units validation_selected",
    "ads":"channel treatment_n control_n treatment_orders control_orders treatment_cvr counterfactual_cvr lift_pp incremental_orders incremental_revenue_inr ad_spend_inr attributed_roas incremental_roas incremental_profit_inr marketing_roi marketing_roi_ci_low marketing_roi_ci_high profit_evidence",
    "budgets":"budget_inr budget_multiple scenario elasticity_assumed stress_assumed margin_assumed incremental_revenue_inr incremental_profit_inr incremental_roas marketing_roi base_anchor_profit_low_inr base_anchor_profit_high_inr extrapolated_beyond_observed_spend",
    "conversion_models":"model train_customers test_customers test_conversion_rate roc_auc average_precision brier_score accuracy_at_0_5 balanced_accuracy_at_0_5",
}
STR={"month","region","product","model","split","start_month","end_month","channel","scenario","profit_evidence"}
BOOL={"validation_selected","outside_observed_univariate_range","extrapolated_beyond_observed_spend"}

def parse(key,v):
    if key in STR:return v
    if key in BOOL:
        if v not in {"True","False"}:raise ValueError(f"Unexpected boolean {key}={v}")
        return v=="True"
    if v in {"",None}:return None
    val=float(v)
    if not math.isfinite(val):raise ValueError(f"Non-finite dashboard value {key}")
    return int(val) if val.is_integer() else val

def load_data(out=OUT):
    payload={};sources=[]
    for name,filename in FILES.items():
        path=out/filename;raw=path.read_bytes()
        with path.open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        cols=FIELDS[name].split()
        if not rows or not set(cols).issubset(rows[0]):raise ValueError(f"Incomplete {filename}")
        payload[name]=[{k:parse(k,r[k]) for k in cols} for r in rows]
        sources.append({"file":filename,"rows":len(rows),"sha256":hashlib.sha256(raw).hexdigest()})
    payload["sources"]=sources
    validate(payload)
    return payload

def validate(d):
    ads=d["ads"];overall=next(r for r in ads if r["channel"]=="Overall")
    channels=[r for r in ads if r["channel"]!="Overall"]
    for key in ["ad_spend_inr","incremental_revenue_inr","incremental_profit_inr","incremental_orders",
                "treatment_n","control_n","treatment_orders","control_orders"]:
        assert math.isclose(overall[key],sum(r[key] for r in channels),abs_tol=.02),key
    assert math.isclose(overall["incremental_profit_inr"]/overall["ad_spend_inr"],overall["marketing_roi"],abs_tol=1e-6)
    selected={r["model"] for r in d["monthly_models"] if r["validation_selected"]}
    assert len(selected)==1
    model=selected.pop()
    val=[r for r in d["monthly_models"] if r["split"]=="Validation"]
    assert min(val,key=lambda r:(r["mae_units"],r["model"]))["model"]==model
    periods={r["month"] for r in d["history"]};pairs={(r["region"],r["product"]) for r in d["history"]}
    assert len(d["history"])==len(periods)*len(pairs)
    assert all(0<=r["units_sold"]<=r["planned_stock_units"] for r in d["history"])
    assert all(0<=r["predicted_units_sold"]<=r["planned_stock_units"]+1e-6 for r in d["scenarios"])
    assert all(r["model"]==model for r in d["scenarios"])
    for r in d["scenarios"]:
        assert math.isclose(r["predicted_units_sold"]*(r["effective_price_inr"]-r["unit_cost_inr"])-r["ad_spend_inr"],r["predicted_contribution_after_ads_inr"],abs_tol=.02)
        assert math.isclose(r["predicted_units_sold"]*r["effective_price_inr"],r["predicted_revenue_inr"],abs_tol=.02)
    hold=[r for r in d["predictions"] if r["model"]==model]
    metric=next(r for r in d["monthly_models"] if r["model"]==model and r["split"]=="Test")
    assert len(hold)==metric["rows"]
    assert math.isclose(sum(abs(r["predicted_units_sold"]-r["units_sold"]) for r in hold)/len(hold),metric["mae_units"],abs_tol=1e-6)
    assert all(r["incremental_profit_inr"]==r["incremental_profit_inr"] for r in d["budgets"])
    return True

def main():
    d=load_data();html=TEMPLATE.read_text(encoding="utf-8")
    assert html.count("/*__DASHBOARD_DATA__*/")==1
    data=json.dumps(d,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    target=ROOT/"docs"/"index.html";target.parent.mkdir(exist_ok=True)
    target.write_text(html.replace("/*__DASHBOARD_DATA__*/",data),encoding="utf-8")
    print(f"Built {target} ({target.stat().st_size:,} bytes); reconciled seven sources.")
if __name__=="__main__":main()
