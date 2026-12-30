"""Reproducible synthetic randomized advertising incrementality experiment."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHANNELS = {
    "Search":  {"base": .054, "lift": .024, "cpaudience": 9.00},
    "Social":  {"base": .043, "lift": .016, "cpaudience": 5.00},
    "Display": {"base": .031, "lift": .002, "cpaudience": 4.50},
}
SEGMENTS = {"New": (0.0, 2200.0), "Returning": (.025, 2900.0)}
MARGIN = .42

def simulate(n_per_channel=20000, seed=2026):
    if n_per_channel < 4 or n_per_channel % 4:
        raise ValueError("n_per_channel must be a positive multiple of 4")
    rng = np.random.default_rng(seed)
    rows=[]
    count=0
    for channel, p in CHANNELS.items():
        for segment, (extra, mean_order) in SEGMENTS.items():
            n=n_per_channel//2
            assigned=np.repeat([0,1], n//2)
            rng.shuffle(assigned)
            converted=rng.binomial(1,p["base"]+extra+assigned*p["lift"])
            # Lognormal amounts vary by customer segment; treatment only changes conversion probability.
            order=rng.lognormal(np.log(mean_order)-.5*.38**2,.38,n)
            revenue=np.round(order*converted,2)
            spend=np.round(assigned*p["cpaudience"],2)
            rows.append(pd.DataFrame({"customer_id":np.arange(count,count+n), "channel":channel,
              "segment":segment,"assigned_ad":assigned,"converted":converted,
              "revenue_inr":revenue,"ad_spend_inr":spend}))
            count+=n
    df=pd.concat(rows,ignore_index=True)
    return df.sample(frac=1,random_state=seed).reset_index(drop=True)

def validate(df):
    cols={"customer_id","channel","segment","assigned_ad","converted","revenue_inr","ad_spend_inr"}
    if not cols.issubset(df.columns) or df[list(cols)].isna().any().any():
        raise ValueError("missing data or field")
    if df.empty or not np.isfinite(df[["revenue_inr","ad_spend_inr"]].to_numpy(dtype=float)).all():
        raise ValueError("empty dataset or nonfinite financial amounts")
    if df.customer_id.duplicated().any():
        raise ValueError("duplicate customer_id")
    if not df.assigned_ad.isin([0,1]).all() or not df.converted.isin([0,1]).all():
        raise ValueError("invalid binary values")
    if (df[["revenue_inr","ad_spend_inr"]]<0).any().any():
        raise ValueError("negative financial values")
    if (df.loc[df.converted==0,"revenue_inr"]!=0).any():
        raise ValueError("nonconverters must have zero revenue")
    if (df.loc[df.assigned_ad==0,"ad_spend_inr"]!=0).any():
        raise ValueError("holdout must have no ad spend")
    if (df.groupby(["channel","segment"]).assigned_ad.nunique() != 2).any():
        raise ValueError("missing treatment/control arm in stratum")
    if (df.groupby(["channel","segment","assigned_ad"]).size()<2).any():
        raise ValueError("each stratum/arm must have at least two independent customers")
    if (df.groupby("channel").ad_spend_inr.sum()<=0).any():
        raise ValueError("each analyzed channel needs positive observed ad spend")

def estimate(df, margin=MARGIN):
    if not 0 <= margin <= 1:
        raise ValueError("margin must be in [0,1]")
    validate(df)
    by=[]
    for _, g in df.groupby(["channel","segment"],sort=True):
        t=g[g.assigned_ad==1]; c=g[g.assigned_ad==0]; nt=len(t)
        by.append((nt,len(c),t.converted.sum(),c.converted.sum(),t.revenue_inr.sum(),
                   c.revenue_inr.sum(),t.ad_spend_inr.sum(),
                   nt*c.converted.mean(),nt*c.revenue_inr.mean()))
    a=np.asarray(by,dtype=float).sum(axis=0)
    nt,nc,tc,cc,tr,cr,spend,expected_c,expected_rev=a
    inc_orders=tc-expected_c
    inc_rev=tr-expected_rev
    profit=margin*inc_rev-spend
    return {"treatment_n":int(nt),"control_n":int(nc),"treatment_orders":int(tc),
      "control_orders":int(cc),"treatment_cvr":tc/nt,"counterfactual_cvr":expected_c/nt,
      "lift_pp":100*(tc-expected_c)/nt,
      "relative_lift":(tc-expected_c)/expected_c if expected_c else np.nan,
      "treatment_revenue_inr":tr,"counterfactual_revenue_inr":expected_rev,
      "incremental_orders":inc_orders,"incremental_revenue_inr":inc_rev,"ad_spend_inr":spend,
      "attributed_roas":tr/spend if spend else np.nan,
      "incremental_roas":inc_rev/spend if spend else np.nan,
      "incremental_profit_inr":profit,
      "cost_per_incremental_order_inr":spend/inc_orders if inc_orders>0 else np.nan,
      "marketing_roi":profit/spend if spend else np.nan,
      "break_even_margin":spend/inc_rev if inc_rev>0 else np.nan}

def bootstrap(df, margin=MARGIN, replicates=1200, seed=42):
    """Stratified nonparametric bootstrap: resample within each arm/stratum."""
    rng=np.random.default_rng(seed)
    inc_rev=np.zeros(replicates); inc_orders=np.zeros(replicates)
    for _,g in df.groupby(["channel","segment"],sort=True):
        t=g[g.assigned_ad==1][["revenue_inr","converted"]].to_numpy()
        c=g[g.assigned_ad==0][["revenue_inr","converted"]].to_numpy()
        for j in range(replicates):
            ts=t[rng.integers(len(t),size=len(t))]
            cs=c[rng.integers(len(c),size=len(c))]
            delta=len(t)*(ts.mean(axis=0)-cs.mean(axis=0))
            inc_rev[j]+=delta[0]; inc_orders[j]+=delta[1]
    spend=df.ad_spend_inr.sum()
    profit=margin*inc_rev-spend
    results={}
    for name, values in (("incremental_revenue",inc_rev),("incremental_orders",inc_orders),
                          ("incremental_profit",profit),("marketing_roi",profit/spend if spend else np.full(replicates,np.nan))):
        results[f"{name}_ci_low"],results[f"{name}_ci_high"]=np.quantile(values,[.025,.975])
    return results

def holm_adjust(p_values):
    """Holm correction for the channel conversion-test family."""
    p=np.asarray(p_values,float); order=np.argsort(p); sorted_p=p[order]
    adj=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*sorted_p))
    out=np.empty_like(adj); out[order]=adj
    return out

def analyze(df,margin=MARGIN,replicates=1200,seed=2026):
    rows=[]
    for idx,(name,g) in enumerate([("Overall",df),*list(df.groupby("channel",sort=True))]):
        est=estimate(g,margin)
        # Fisher exact test for a balanced (by design) experiment; CIs use stratified bootstrap.
        t=g[g.assigned_ad==1]; c=g[g.assigned_ad==0]
        table=[[int(t.converted.sum()),int(len(t)-t.converted.sum())],
               [int(c.converted.sum()),int(len(c)-c.converted.sum())]]
        p=fisher_exact(table).pvalue
        rows.append({"channel":name,**est,**bootstrap(g,margin,replicates,seed+idx), "conversion_p_value":p})
    result=pd.DataFrame(rows)
    result["channel_p_holm"]=np.nan
    result.loc[result.channel!="Overall","channel_p_holm"]=holm_adjust(result.loc[result.channel!="Overall","conversion_p_value"])
    # Simple sparse-data guard: percentile bootstrap can be degenerate with tiny
    # samples or few observed conversions. This threshold is a warning rule,
    # not a formal power calculation.
    enough=(result.treatment_n>=100)&(result.control_n>=100)&(result.treatment_orders>=10)&(result.control_orders>=10)
    result["data_sufficiency"]=np.where(enough,"passes basic event-count screen","sparse data — interpretation limited")
    result["profit_evidence"]=np.select([enough&(result.incremental_profit_ci_low>0),enough&(result.incremental_profit_ci_high<0)],
                                        ["positive","negative"],default="inconclusive")
    return result

def plot(result, path, label="Synthetic randomized holdout"):
    r=result[result.channel!="Overall"].copy()
    colors=["#2563eb","#14b8a6","#fb923c"]
    fig,ax=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
    x=np.arange(len(r)); w=.34
    ax[0].bar(x-w/2,r.attributed_roas,w,label="Attributed ROAS",color="#a5b4fc")
    ax[0].bar(x+w/2,r.incremental_roas,w,label="Incremental ROAS",color="#2563eb")
    ax[0].set_xticks(x,r.channel); ax[0].set_ylabel("Revenue / ad spend (×)")
    ax[0].set_title("Attribution overstates impact"); ax[0].legend(frameon=False)
    roi=r.marketing_roi*100
    err=np.vstack([roi-r.marketing_roi_ci_low*100,r.marketing_roi_ci_high*100-roi])
    ax[1].bar(x,roi,color=colors,yerr=np.maximum(err,0),capsize=5)
    ax[1].axhline(0,color="#334155",lw=1)
    ax[1].set_xticks(x,r.channel); ax[1].set_ylabel("Incremental marketing ROI (%)")
    ax[1].set_title("Profit after ad spend (95% bootstrap CI)")
    fig.suptitle(f"Marketing incrementality experiment  |  {label}",fontsize=16,fontweight="bold")
    for a in ax:
        a.spines[["top","right"]].set_visible(False); a.grid(axis="y",alpha=.18); a.set_axisbelow(True)
    fig.savefig(path,dpi=180,bbox_inches="tight"); plt.close(fig)

def required_sample_per_arm(baseline, mde_pp, power=.80, alpha=.05):
    """Approximate equal-arm sample size for a two-sided conversion test."""
    p1=float(baseline); p2=p1+float(mde_pp)/100
    if not 0<p1<p2<1 or not 0<power<1 or not 0<alpha<1:
        raise ValueError("invalid baseline, lift, power or alpha")
    pooled=(p1+p2)/2
    z_alpha=norm.ppf(1-alpha/2); z_power=norm.ppf(power)
    n=(z_alpha*np.sqrt(2*pooled*(1-pooled))+z_power*np.sqrt(p1*(1-p1)+p2*(1-p2)))**2/(p2-p1)**2
    return int(np.ceil(n))

def business_report(result, margin, label, path, base_cvr, mde_pp):
    overall=result[result.channel=="Overall"].iloc[0]
    lines=["# Marketing decision report",f"**Data mode:** {label}. Contribution margin: {margin:.0%}.",
           "", "## Business outcome",
           f"- Additional orders: {overall.incremental_orders:,.1f}",
           f"- Additional revenue: INR {overall.incremental_revenue_inr:,.0f}",
           f"- Incremental profit after advertising cost: INR {overall.incremental_profit_inr:,.0f}",
           f"- Marketing ROI: {overall.marketing_roi:.1%} (95% CI {overall.marketing_roi_ci_low:.1%}–{overall.marketing_roi_ci_high:.1%})",
           "", "## Which channel needs an action?"]
    for _,r in result[result.channel!="Overall"].iterrows():
        action={"positive":"Candidate for a controlled scale-up test; measure marginal ROI.",
                "negative":"Candidate to review spend or redesign campaign; confirm with another test.",
                "inconclusive":"Do not declare win/loss. Continue or redesign experiment to reduce uncertainty."}[r.profit_evidence]
        lines.append(f"- **{r.channel}:** ROI {r.marketing_roi:.1%} (95% CI {r.marketing_roi_ci_low:.1%}–{r.marketing_roi_ci_high:.1%}). {r.data_sufficiency}. {action}")
    n=required_sample_per_arm(base_cvr,mde_pp)
    lines.extend(["", "## Plan the next experiment",
                  f"Approximate sample size: {n:,} independent customers per arm ({2*n:,} total), for baseline CVR {base_cvr:.1%}, minimum detectable absolute lift {mde_pp:.2f} percentage points, 80% power and two-sided 5% alpha.",
                  "Use a larger sample for multiple channels, cluster assignment, attrition or smaller effects. This plans a conversion test, not profit precision.",
                  "", "## Before a real spending decision",
                  "Use randomized assignment, reconcile costs and refunds, check missing events/contamination, and validate margin with finance. A positive average historical ROI does not establish marginal ROI as spend scales. No live ads or purchases are performed."])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-per-channel",type=int,default=20000)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--margin",type=float,default=MARGIN)
    p.add_argument("--replicates",type=int,default=1200)
    p.add_argument("--input",type=Path,help="Local customer-level randomized experiment CSV. Omit to simulate.")
    p.add_argument("--output",type=Path,help="Output folder (defaults to outputs for simulation, business_outputs for CSV).")
    p.add_argument("--baseline-cvr",type=float,default=.05,help="Planning baseline conversion as a decimal.")
    p.add_argument("--mde-pp",type=float,default=1.0,help="Minimum detectable conversion lift in percentage points.")
    a=p.parse_args()
    if a.replicates<100: p.error("at least 100 bootstrap replicates")
    a.output = a.output or Path("business_outputs" if a.input else "outputs")
    a.output.mkdir(parents=True,exist_ok=True)
    label="User-supplied randomized experiment (not independently validated)" if a.input else "Synthetic randomized holdout"
    df=pd.read_csv(a.input) if a.input else simulate(a.n_per_channel,a.seed)
    validate(df)
    estimates=analyze(df,a.margin,a.replicates,a.seed)
    # Never export or duplicate raw user-supplied customer-level commercial data.
    if not a.input: df.to_csv(a.output/"synthetic_experiment.csv",index=False)
    estimates.to_csv(a.output/"incrementality_results.csv",index=False,float_format="%.8f")
    balance=df.groupby(["channel","segment","assigned_ad"],as_index=False).agg(customers=("customer_id","count"))
    balance.to_csv(a.output/"randomization_balance.csv",index=False)
    sens=pd.DataFrame([{"channel":k,"margin":m,**{j:estimate(g,m)[j] for j in ["incremental_profit_inr","marketing_roi"]}}
       for k,g in [("Overall",df),*list(df.groupby("channel",sort=True))] for m in (.30,.42,.55)])
    sens.to_csv(a.output/"margin_sensitivity.csv",index=False,float_format="%.8f")
    plot(estimates,a.output/"incrementality_dashboard.png",label)
    business_report(estimates,a.margin,label,a.output/"business_decision_report.md",a.baseline_cvr,a.mde_pp)
    print(estimates[["channel","treatment_n","control_n","incremental_orders","incremental_revenue_inr","ad_spend_inr",
                     "incremental_profit_inr","attributed_roas","incremental_roas","marketing_roi","profit_evidence"]].to_string(index=False))

if __name__=="__main__":
    main()
