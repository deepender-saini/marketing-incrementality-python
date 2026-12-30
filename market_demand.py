"""Monthly product-market unit sales planning with temporal ML benchmarks.

Forecast units sold one month ahead, from known-at-plan-time factors and past
observed sales. Monthly stock caps apply. Scenarios are not causal claims.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor

AREA_FACTORS={"Rohini":1.12,"Noida":1.18,"Dwarka":1.03,"Faridabad":.89,"Gurugram":1.16,"Ghaziabad":.92}
PRODUCTS={"Regular 8-pack":(76,44,580),"XL 12-pack":(132,75,445),
          "Overnight 10-pack":(145,86,344),"Value 20-pack":(207,124,296)}
DATE="month"; KEYS=["region","product"]; TARGET="units_sold"
PLAN=["list_price_inr","discount_pct","competitor_price_inr","ad_spend_inr","planned_stock_units","unit_cost_inr"]
RAW=[DATE,*KEYS,*PLAN,TARGET]
CATEGORICAL=KEYS
LAGS=[1,2,3,12]
HISTORY=[*(f"lag_{lag}" for lag in LAGS),"rolling_3"]
NUMERIC=[*PLAN,"effective_price_inr","price_vs_competitor","season_sin","season_cos","month_index",*HISTORY]
FEATURES=[*CATEGORICAL,*NUMERIC]
BASELINES=["Seasonal naive","Trailing 3-month mean"]
MODELS=[*BASELINES,"Linear Regression","Decision Tree","Random Forest","CatBoost"]


def simulate(n_months=72,seed=2026):
    """One reproducible, entirely synthetic record per month × area × generic SKU."""
    if n_months<36:raise ValueError("at least 36 complete months needed")
    rng=np.random.default_rng(seed)
    dates=pd.date_range("2021-01-01",periods=n_months,freq="MS")
    rows=[]
    for region,area_scale in AREA_FACTORS.items():
        for sku,(base_price,cost,base_sales) in PRODUCTS.items():
            state=base_sales*area_scale
            for i,date in enumerate(dates):
                cyc=np.sin(2*np.pi*(date.month-1)/12)
                # Planning variables are chosen before realized sales.
                price=round(base_price*rng.uniform(.92,1.09),2)
                discount=float(rng.choice([0,.05,.10,.15],p=[.30,.35,.25,.10]))
                comp=round(base_price*rng.uniform(.88,1.14),2)
                ad=float(rng.choice([0,2500,5000,7500,10000,12500,15000]))
                stock=int(round(base_sales*area_scale*rng.uniform(.88,1.60)+rng.uniform(45,170)))
                eff=price*(1-discount)
                target_mean=base_sales*area_scale*(1+.12*cyc+.0018*i)
                # Illustrative structural data-generating assumptions, not empirical facts.
                desired=(.4*state+.6*target_mean-.85*target_mean*(eff/comp-1)+22*np.sqrt(ad/2500))
                demand=max(0,int(round(rng.normal(desired,max(13,.047*target_mean)))))
                state=demand; sold=min(demand,stock)
                rows.append([date,region,sku,price,discount,comp,ad,stock,cost,sold])
    return pd.DataFrame(rows,columns=RAW).sort_values([DATE,*KEYS]).reset_index(drop=True)


def validate(df):
    missing=set(RAW)-set(df.columns)
    if missing:raise ValueError(f"missing required fields: {sorted(missing)}")
    d=df[RAW].copy()
    if d.empty or d.isna().any().any():raise ValueError("missing observations or empty dataset")
    d[DATE]=pd.to_datetime(d[DATE],errors="raise")
    if (d[DATE].dt.normalize()!=d[DATE]).any() or (d[DATE].dt.day!=1).any():
        raise ValueError("month must be first day of month without a time")
    for col in KEYS:
        d[col]=d[col].astype(str).str.strip()
        if (d[col]=="").any():raise ValueError("blank region/product")
    for col in [*PLAN,TARGET]:d[col]=pd.to_numeric(d[col],errors="raise")
    if not np.isfinite(d[[*PLAN,TARGET]].to_numpy(dtype=float)).all():raise ValueError("non-finite numeric field")
    if (d[["list_price_inr","competitor_price_inr"]]<=0).any().any():raise ValueError("prices must be positive")
    if (d[["ad_spend_inr","unit_cost_inr","planned_stock_units",TARGET]]<0).any().any():
        raise ValueError("negative stock, target, cost or ad spend")
    if not d.discount_pct.between(0,.95).all():raise ValueError("discount must be decimal fraction 0 to .95")
    if not np.allclose(d.planned_stock_units,np.round(d.planned_stock_units)) or not np.allclose(d[TARGET],np.round(d[TARGET])):
        raise ValueError("stock/sales counts must be integers")
    if (d[TARGET]>d.planned_stock_units).any():raise ValueError("sold units exceed planned sellable stock; reconcile allocation")
    if d.duplicated([DATE,*KEYS]).any():raise ValueError("duplicate month/region/product")
    dates=pd.DatetimeIndex(sorted(d[DATE].unique()))
    if len(dates)<36 or not (dates==pd.date_range(dates[0],dates[-1],freq="MS")).all():
        raise ValueError("at least 36 consecutive monthly observations needed")
    if (d.groupby(KEYS)[DATE].nunique()!=len(dates)).any():
        raise ValueError("incomplete monthly panel; reconcile missing area/product months")
    return d.sort_values([DATE,*KEYS]).reset_index(drop=True)


def calendar_price_features(df):
    d=df.copy()
    d["effective_price_inr"]=d.list_price_inr*(1-d.discount_pct)
    d["price_vs_competitor"]=d.effective_price_inr/d.competitor_price_inr
    d["season_sin"]=np.sin(2*np.pi*(d[DATE].dt.month-1)/12)
    d["season_cos"]=np.cos(2*np.pi*(d[DATE].dt.month-1)/12)
    d["month_index"]=(d[DATE].dt.year-2021)*12+d[DATE].dt.month-1
    return d


def feature_history(raw):
    d=calendar_price_features(validate(raw))
    for lag in LAGS:d[f"lag_{lag}"]=d.groupby(KEYS,sort=False)[TARGET].shift(lag)
    d["rolling_3"]=d[["lag_1","lag_2","lag_3"]].mean(axis=1,skipna=False)
    return d.dropna(subset=HISTORY).reset_index(drop=True)


def split_months(d,val_months=6,test_months=6):
    months=pd.DatetimeIndex(sorted(d[DATE].unique()))
    if min(val_months,test_months)<3 or len(months)-val_months-test_months<12:
        raise ValueError("need >=12 training months and >=3 each validation and test after lags")
    a=len(months)-val_months-test_months;b=len(months)-test_months
    return (d[d[DATE].isin(months[:a])].copy(),d[d[DATE].isin(months[a:b])].copy(),d[d[DATE].isin(months[b:])].copy())


def build_model(name,seed):
    if name in BASELINES:return None
    if name=="CatBoost":
        return CatBoostRegressor(iterations=300,depth=5,learning_rate=.06,loss_function="RMSE",
            random_seed=seed,thread_count=2,verbose=False,allow_writing_files=False,cat_features=CATEGORICAL)
    est={"Linear Regression":LinearRegression(),
         "Decision Tree":DecisionTreeRegressor(max_depth=6,min_samples_leaf=10,random_state=seed),
         "Random Forest":RandomForestRegressor(n_estimators=200,max_depth=8,min_samples_leaf=5,random_state=seed,n_jobs=2)}[name]
    preprocess=ColumnTransformer([("category",OneHotEncoder(handle_unknown="ignore"),CATEGORICAL),("numeric","passthrough",NUMERIC)])
    return Pipeline([("preprocess",preprocess),("regressor",est)])


def fit_model(name,d,seed):
    model=build_model(name,seed)
    if model is not None:model.fit(d[FEATURES],d[TARGET])
    return model


def predict(name,model,df):
    if name=="Seasonal naive":raw=df.lag_12.to_numpy(dtype=float)
    elif name=="Trailing 3-month mean":raw=df.rolling_3.to_numpy(dtype=float)
    else:raw=np.asarray(model.predict(df[FEATURES]),dtype=float)
    return np.clip(raw,0,df.planned_stock_units.to_numpy(dtype=float))


def metrics(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    den=y.sum()
    return {"mae_units":mean_absolute_error(y,p),"rmse_units":np.sqrt(mean_squared_error(y,p)),
            "wape":np.abs(y-p).sum()/den if den else np.nan}


def rank_metrics(d,p):
    # At the area/month level, choose the product with highest predicted units.
    z=d[[DATE,*KEYS,TARGET]].copy().reset_index(drop=True);z["predicted"]=p
    hits=[];regrets=[]
    for _,g in z.groupby([DATE,"region"]):
        pick=g.sort_values(["predicted","product"],ascending=[False,True]).iloc[0];best=g[TARGET].max()
        hits.append(float(pick[TARGET]==best));regrets.append(float(best-pick[TARGET]))
    return {"top_product_hit_rate":np.mean(hits),"average_top_product_regret_units":np.mean(regrets)}


def evaluate(d,seed=2026,val_months=6,test_months=6):
    train,val,test=split_months(d,val_months,test_months)
    trainval=pd.concat([train,val],ignore_index=True);rows=[];detail=[]
    for name in MODELS:
        m=fit_model(name,train,seed);pv=predict(name,m,val)
        rows.append({"model":name,"split":"Validation","months":val[DATE].nunique(),"rows":len(val),
            "start_month":val[DATE].min().date().isoformat(),"end_month":val[DATE].max().date().isoformat(),
            **metrics(val[TARGET],pv),**rank_metrics(val,pv)})
    # Model choice takes place before examining any test results.
    selected=min(rows,key=lambda r:(r["mae_units"],r["model"]))["model"]
    for name in MODELS:
        m=fit_model(name,trainval,seed);pt=predict(name,m,test)
        rows.append({"model":name,"split":"Test","months":test[DATE].nunique(),"rows":len(test),
            "start_month":test[DATE].min().date().isoformat(),"end_month":test[DATE].max().date().isoformat(),
            **metrics(test[TARGET],pt),**rank_metrics(test,pt)})
        z=test[[DATE,*KEYS,TARGET,"planned_stock_units"]].copy()
        z["predicted_units_sold"]=pt;z["model"]=name;detail.append(z)
    report=pd.DataFrame(rows);report["validation_selected"]=report.model.eq(selected)
    return selected,report,pd.concat(detail,ignore_index=True)


def default_scenarios(raw):
    """Compare within-area/SKU monthly historical price/promotion/ad settings."""
    d=validate(raw); next_month=d[DATE].max()+pd.offsets.MonthBegin(1);rows=[]
    for (region,prod),g in d.groupby(KEYS):
        latest=g.sort_values(DATE).iloc[-1]
        ds=np.unique(np.quantile(g.discount_pct,[.1,.5,.9],method="nearest"))
        ads=np.unique(np.quantile(g.ad_spend_inr,[.1,.5,.9],method="nearest"))
        prices=np.unique(np.quantile(g.list_price_inr,[.25,.5,.75],method="nearest"))
        for pr in prices:
            for di in ds:
                for ad in ads:
                    rows.append({DATE:next_month,"region":region,"product":prod,
                        "list_price_inr":float(pr),"discount_pct":float(di),
                        "competitor_price_inr":latest.competitor_price_inr,
                        "ad_spend_inr":float(ad),"planned_stock_units":int(latest.planned_stock_units),
                        "unit_cost_inr":float(latest.unit_cost_inr)})
    return pd.DataFrame(rows)


def scenario_features(raw,plans):
    d=validate(raw);cols=[DATE,*KEYS,*PLAN]
    if set(cols)-set(plans.columns):raise ValueError("scenario CSV missing fields: "+str(sorted(set(cols)-set(plans.columns))))
    p=plans[cols].copy()
    if p.empty or p.isna().any().any():raise ValueError("empty/missing scenario values")
    p[DATE]=pd.to_datetime(p[DATE],errors="raise")
    if not (p[DATE]==d[DATE].max()+pd.offsets.MonthBegin(1)).all():
        raise ValueError("scenarios must target exactly the next month after latest complete history")
    for col in KEYS:p[col]=p[col].astype(str).str.strip()
    for col in PLAN:p[col]=pd.to_numeric(p[col],errors="raise")
    if not np.isfinite(p[PLAN].to_numpy(dtype=float)).all() or (p[["ad_spend_inr","planned_stock_units","unit_cost_inr"]]<0).any().any() or (p[["list_price_inr","competitor_price_inr"]]<=0).any().any():
        raise ValueError("invalid scenario prices, stocks, costs or ad spend")
    if not p.discount_pct.between(0,.95).all() or not np.allclose(p.planned_stock_units,np.round(p.planned_stock_units)):
        raise ValueError("discount fraction or integer stock invalid")
    if p.duplicated(cols).any():raise ValueError("duplicate scenario plan")
    support=d.groupby(KEYS)[PLAN].agg(["min","max"]);records=[]
    for key,g in d.groupby(KEYS):
        tail=g.sort_values(DATE)[TARGET].tail(12).to_numpy()[::-1]
        records.append({"region":str(key[0]),"product":str(key[1]),
            **{f"lag_{lag}":tail[lag-1] for lag in LAGS},"rolling_3":tail[:3].mean()})
    p=p.merge(pd.DataFrame(records),on=KEYS,how="left",validate="many_to_one")
    if p[HISTORY].isna().any().any():raise ValueError("scenario region/product absent from historical panel")
    def out_of_range(r):
        a=support.loc[(r.region,r['product'])]
        return any(r[col]<a[(col,"min")]-1e-9 or r[col]>a[(col,"max")]+1e-9 for col in PLAN)
    p["outside_observed_univariate_range"]=p.apply(out_of_range,axis=1)
    return calendar_price_features(p)


def plan(raw,selected,seed=2026,scenarios=None):
    d=validate(raw);features=feature_history(d)
    candidates=scenario_features(d,default_scenarios(d) if scenarios is None else scenarios)
    m=fit_model(selected,features,seed)
    candidates["predicted_units_sold"]=predict(selected,m,candidates)
    candidates["predicted_revenue_inr"]=candidates.predicted_units_sold*candidates.effective_price_inr
    candidates["predicted_contribution_after_ads_inr"]=candidates.predicted_units_sold*(
        candidates.effective_price_inr-candidates.unit_cost_inr)-candidates.ad_spend_inr
    candidates["model"]=selected
    candidates["stock_capacity_utilization"]=np.divide(candidates.predicted_units_sold,
        candidates.planned_stock_units,out=np.zeros(len(candidates)),where=candidates.planned_stock_units!=0)
    candidates["in_support_rank_by_units"]=np.nan;candidates["secondary_rank_by_contribution"]=np.nan
    ok=candidates[~candidates.outside_observed_univariate_range]
    candidates.loc[ok.index,"in_support_rank_by_units"]=ok.predicted_units_sold.rank(ascending=False,method="min")
    candidates.loc[ok.index,"secondary_rank_by_contribution"]=ok.predicted_contribution_after_ads_inr.rank(ascending=False,method="min")
    candidates=candidates.sort_values(["outside_observed_univariate_range","predicted_units_sold","predicted_contribution_after_ads_inr"],ascending=[True,False,False])
    return candidates[[DATE,*KEYS,*PLAN,"effective_price_inr","predicted_units_sold","predicted_revenue_inr",
        "predicted_contribution_after_ads_inr","model","outside_observed_univariate_range","stock_capacity_utilization",
        "in_support_rank_by_units","secondary_rank_by_contribution"]].reset_index(drop=True)


def best_area_product_plans(candidates):
    ok=candidates[~candidates.outside_observed_univariate_range]
    return ok.sort_values(["predicted_units_sold","predicted_contribution_after_ads_inr"],ascending=[False,False]).drop_duplicates(KEYS)


def plot_summary(report,candidates,path,label):
    test=report[report.split=="Test"].sort_values("mae_units")
    selected=report[report.validation_selected].model.iloc[0]
    best=best_area_product_plans(candidates).head(6).sort_values("predicted_units_sold")
    fig,axs=plt.subplots(2,1,figsize=(11,9.4),height_ratios=[1.,1.2])
    fig.patch.set_facecolor("#f8fafc");fig.subplots_adjust(left=.24,right=.94,top=.82,bottom=.13,hspace=.72)
    fig.text(.065,.96,"MARKET DEMAND  /  MONTHLY PRODUCT & AREA PLANNING",fontsize=11,color="#087f78",fontweight="bold")
    fig.text(.065,.91,"Which product could sell most next month?",fontsize=22,color="#11243c",fontweight="bold")
    fig.text(.065,.867,label+"  •  Chronological holdout and next-month scenarios.",fontsize=11,color="#475569")
    ax=axs[0];colors=["#087f78" if x==selected else "#94a3b8" for x in test.model]
    ax.barh(test.model,test.mae_units,color=colors);ax.invert_yaxis();ax.set_xlim(0,max(test.mae_units)*1.25)
    for i,v in enumerate(test.mae_units):ax.text(v+max(test.mae_units)*.026,i,f"{v:.2f}",va="center",weight="bold",fontsize=11)
    ax.set_title("01  /  Held-out monthly forecast error  |  teal = selected on validation",loc="left",fontweight="bold",fontsize=14,pad=10)
    ax.set_xlabel("Mean absolute error (monthly units)  •  lower is better")
    ax=axs[1]
    if best.empty:ax.axis("off");ax.text(0,.5,"No in-range plans; supply in-range candidates.",fontsize=15)
    else:
        labs=[f"{r.region} · {r['product']}" for _,r in best.iterrows()]
        vals=best.predicted_units_sold.to_numpy();maximum=max(vals.max(),1)
        ax.barh(labs,vals,color="#087f78",height=.64);ax.set_xlim(0,maximum*1.48)
        for i,(_,r) in enumerate(best.iterrows()):ax.text(r.predicted_units_sold+.018*maximum,i,
            f"{r.predicted_units_sold:,.0f} units  |  ₹{r.predicted_contribution_after_ads_inr:,.0f}*",va="center",fontsize=10,weight="bold")
        ax.set_title("02  /  Top monthly unit-sales scenarios (one per area/SKU)",loc="left",fontweight="bold",fontsize=14,pad=10)
        ax.set_xlabel("Predicted units sold in the next month")
    for a in axs:
        a.set_facecolor("#f8fafc");a.grid(axis="x",alpha=.16);a.set_axisbelow(True)
        for sp in ["top","right"]:a.spines[sp].set_visible(False)
    fig.text(.065,.055,"Synthetic scenario planning; price/promotions/advertising associations are not causal guarantees.",fontsize=10,color="#475569")
    fig.text(.065,.032,"*Contribution = predicted units × (effective price − unit cost) − ad spend; secondary KPI; excludes other fixed costs.",fontsize=10,color="#475569")
    fig.savefig(path,dpi=170,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)


def write_report(report,candidates,path,label,selected):
    test=report[report.split=="Test"].sort_values("mae_units");best=best_area_product_plans(candidates).head(8)
    lines=["# Monthly product-market unit sales planning",f"**Data mode:** {label}","",
           "Target: observed monthly units sold one month ahead, capped by planned sellable stock; not latent unconstrained demand.",
           f"Model selected by validation MAE only: **{selected}**. Every model uses the same chronological holdout rows.",
           "", "| Model | Test MAE (units) ↓ | RMSE ↓ | WAPE ↓ | Top-product hit rate ↑ |",
           "|---|---:|---:|---:|---:|"]
    for _,r in test.iterrows():lines.append(f"| {r.model} | {r.mae_units:.2f} | {r.rmse_units:.2f} | {r.wape:.2%} | {r.top_product_hit_rate:.2%} |")
    lines.extend(["","## Candidate plans for the next month",
        "Rank in-range candidate scenarios by predicted MONTHLY UNITS SOLD, one top candidate per region/SKU. Contribution after advertising is secondary; ties break by contribution.",
        "Ranges screen individual variables, not whether a joint price/promo/ad combination was previously observed.",
        "", "| Area | Product | List price | Discount | Monthly ad spend | Predicted units | Secondary contribution after ads |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for _,r in best.iterrows():lines.append(f"| {r.region} | {r['product']} | ₹{r.list_price_inr:.2f} | {r.discount_pct:.0%} | ₹{r.ad_spend_inr:,.0f} | {r.predicted_units_sold:.1f} | ₹{r.predicted_contribution_after_ads_inr:,.0f} |")
    lines += ["","## Guardrails",
        "Use inventory, replenishment, margin and budget constraints before choosing a pilot.",
        "Alternative scenarios share audience/capacity and are not additive. The panel does not identify causal pricing or advertising effects.",
        "A stockout censors latent demand; this forecast concerns sellable units. Inputs must be planned/known before the target month, not final realized stock or ad spend.",
        "No personal data or raw business input is exported. Deployment requires source validation, future out-of-time tests and new controlled pricing/advertising experiments.",
        "Rolling one-step evaluation uses earlier observed monthly actuals, not future targets. It is not a validated recursive multi-month forecast. No live purchase or ad spend is performed."]
    if selected in BASELINES:lines.extend(["","Selected model is a persistence baseline: candidate price and advertising inputs do not affect its predicted sales except through stock caps. Do not infer demand response from the scenario ranking."])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Local monthly region/product CSV; omit for synthetic demo")
    p.add_argument("--scenarios",type=Path,help="Optional known-at-plan-time next-month scenario CSV")
    p.add_argument("--output",type=Path)
    p.add_argument("--months",type=int,default=72)
    p.add_argument("--val-months",type=int,default=6);p.add_argument("--test-months",type=int,default=6)
    p.add_argument("--seed",type=int,default=2026);a=p.parse_args()
    label="User-provided monthly data (not independently validated)" if a.input else "Synthetic sanitary-pad SKU demo"
    raw=validate(pd.read_csv(a.input) if a.input else simulate(a.months,a.seed))
    out=a.output or Path("business_outputs" if a.input else "outputs");out.mkdir(parents=True,exist_ok=True)
    d=feature_history(raw);selected,report,details=evaluate(d,a.seed,a.val_months,a.test_months)
    candidates=plan(raw,selected,a.seed,pd.read_csv(a.scenarios) if a.scenarios else None)
    if not a.input:
        raw.to_csv(out/"synthetic_market_monthly.csv",index=False,date_format="%Y-%m-%d")
        details.to_csv(out/"market_monthly_holdout_predictions.csv",index=False,date_format="%Y-%m-%d",float_format="%.6f")
    report.to_csv(out/"market_monthly_model_metrics.csv",index=False,float_format="%.8f")
    candidates.to_csv(out/"market_monthly_scenario_plans.csv",index=False,date_format="%Y-%m-%d",float_format="%.6f")
    best_area_product_plans(candidates).to_csv(out/"market_monthly_top_area_product_plans.csv",index=False,date_format="%Y-%m-%d",float_format="%.6f")
    write_report(report,candidates,out/"market_monthly_report.md",label,selected)
    plot_summary(report,candidates,out/"market_monthly_dashboard.png",label)
    print(report[["model","split","mae_units","rmse_units","wape","top_product_hit_rate","validation_selected"]].to_string(index=False))
    print("Selected on validation:",selected)
    print(best_area_product_plans(candidates).head(6)[["region","product","discount_pct","ad_spend_inr","predicted_units_sold","predicted_contribution_after_ads_inr"]].to_string(index=False))

if __name__=="__main__":main()
