"""Budget scenario projections and held-out conversion classifier.

This module intentionally separates experiment-based incremental effect
estimation, assumption-based budget scenarios and individual conversion prediction.
It never predicts actual future outcomes with a guarantee.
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, accuracy_score, balanced_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from marketing import validate, simulate, analyze, MARGIN

FEATURES = ['channel', 'segment', 'assigned_ad']
SCENARIOS = ('Conservative', 'Base', 'Optimistic')


def forecast(estimates: pd.DataFrame, budgets, margin=MARGIN, elasticity=.8, stress=.2):
    """Fixed-mix projection from a single observed aggregate experimental anchor.

    Scale relative to observed spend: linear below the anchor; above it,
    incremental revenue grows by scale**elasticity. This is an assumed response,
    not fitted to data at multiple spending levels. Stress bounds shift the
    assumed point response by an additive fraction of its absolute value.
    Bootstrap anchor limits are propagated separately using the *base* scale.
    """
    if not np.isfinite([margin, elasticity, stress]).all() or not (0 <= margin <= 1
            and 0 < elasticity <= 1 and 0 <= stress <= 1):
        raise ValueError("margin/stress in [0,1], elasticity in (0,1]")
    rows = estimates.loc[estimates.channel == 'Overall']
    if len(rows) != 1:
        raise ValueError("exactly one Overall experiment estimate required")
    r = rows.iloc[0]
    spend0 = float(r.ad_spend_inr)
    inc0 = float(r.incremental_revenue_inr)
    lo0, hi0 = float(r.incremental_revenue_ci_low), float(r.incremental_revenue_ci_high)
    if not np.isfinite([spend0, inc0, lo0, hi0]).all() or spend0 <= 0 or lo0 > hi0:
        raise ValueError("forecast anchor must have positive spend and finite ordered revenue limits")
    budgets = list(budgets)
    if not budgets:
        raise ValueError("at least one budget is required")
    if len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be unique")
    out = []
    for budget in sorted(budgets):
        budget = float(budget)
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("budgets must be finite and nonnegative")
        scale = budget / spend0
        if scale > 3:
            raise ValueError("budget exceeds 3x observed spend; run a staged experiment instead")
        response = scale if scale <= 1 else scale**elasticity
        base_revenue = inc0*response
        low, high = lo0*response, hi0*response
        low_profit, high_profit = margin*low-budget, margin*high-budget
        for scenario, multiplier in zip(SCENARIOS, [-stress, 0, stress]):
            revenue = base_revenue + multiplier*abs(base_revenue)
            profit = margin*revenue-budget
            out.append({
                "budget_inr": budget, "budget_multiple": scale, "scenario": scenario,
                "elasticity_assumed": elasticity, "stress_assumed": stress,
                "margin_assumed": margin, "fixed_channel_mix": True,
                "anchor_data_sufficiency": r.get("data_sufficiency", "not assessed"),
                "incremental_revenue_inr": revenue, "incremental_profit_inr": profit,
                "incremental_roas": revenue/budget if budget else np.nan,
                "marketing_roi": profit/budget if budget else np.nan,
                "base_anchor_revenue_low_inr": low, "base_anchor_revenue_high_inr": high,
                "base_anchor_profit_low_inr": low_profit, "base_anchor_profit_high_inr": high_profit,
                "extrapolated_beyond_observed_spend": scale > 1,
                "evidence": "Assumption-based scenario; not validated future forecast"
            })
    return pd.DataFrame(out)


def train_tree(df, seed=2026, test_size=.25, max_depth=3, min_samples_leaf=.02, n_estimators=200):
    """Train on assignment/channel/segment only; evaluate once on untouched test rows."""
    validate(df)
    if not 1 <= max_depth <= 5 or not 0 < min_samples_leaf <= .5 or not .1 <= test_size <= .5 or not 10 <= n_estimators <= 500:
        raise ValueError("depth 1–5, leaf fraction >0 to .5, test fraction .1–.5, forest trees 10–500")
    x = df[FEATURES].copy()
    y = df.converted.astype(int)
    counts = y.value_counts()
    if len(df) < 100 or len(counts) < 2 or counts.min() < 10:
        raise ValueError("need at least 100 customers and at least 10 of each outcome for held-out model")
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y)
    if y_test.nunique() < 2:
        raise ValueError("both outcome classes must occur in test set")
    preprocess = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["channel", "segment"]),
        ("assignment", "passthrough", ["assigned_ad"])
    ], verbose_feature_names_out=False)
    tree = DecisionTreeClassifier(random_state=seed, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf)
    model = Pipeline([("preprocess", preprocess), ("tree", tree)])
    forest = Pipeline([("preprocess", clone(preprocess)),
                       ("forest", RandomForestClassifier(n_estimators=n_estimators,
                            random_state=seed, max_depth=max_depth,
                            min_samples_leaf=min_samples_leaf, n_jobs=1))])
    baseline = DummyClassifier(strategy='prior')
    model.fit(X_train, y_train)
    forest.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    evaluation = []
    for name, fitted in [('Prior-only baseline', baseline), ('Decision tree', model),
                         ('Random forest', forest)]:
        prob = fitted.predict_proba(X_test)[:, 1]
        pred = fitted.predict(X_test)
        evaluation.append({"model": name, "train_customers": len(X_train),
                           "test_customers": len(X_test), "test_conversion_rate": float(y_test.mean()),
                           "roc_auc": roc_auc_score(y_test, prob),
                           "average_precision": average_precision_score(y_test, prob),
                           "brier_score": brier_score_loss(y_test, prob),
                           "log_loss": log_loss(y_test, prob, labels=[0, 1]),
                           "accuracy_at_0_5": accuracy_score(y_test, pred),
                           "balanced_accuracy_at_0_5": balanced_accuracy_score(y_test, pred)})
    importance_frames=[]
    examples_frames=[]
    for name,fitted,step in [('Decision tree',model,'tree'),('Random forest',forest,'forest')]:
        feature_names = fitted.named_steps["preprocess"].get_feature_names_out()
        importance = pd.DataFrame({"feature": feature_names,
                      "impurity_importance": fitted.named_steps[step].feature_importances_})
        importance["feature_group"] = importance.feature.map(
            lambda feature: "assigned_ad" if feature == "assigned_ad" else feature.split("_", 1)[0])
        importance = importance.groupby("feature_group", as_index=False).impurity_importance.sum()
        importance=importance.sort_values("impurity_importance", ascending=False).assign(model=name)
        importance_frames.append(importance)
        # Compare two assignment values across identical channel-segment combinations.
        # These are predictive probability diagnostics, not causal effect estimates.
        examples = X_test[["channel", "segment"]].drop_duplicates().sort_values(
            ["channel", "segment"]).reset_index(drop=True)
        not_assigned = examples.assign(assigned_ad=0)
        assigned = examples.assign(assigned_ad=1)
        examples["predicted_probability_no_ad"] = fitted.predict_proba(not_assigned[FEATURES])[:,1]
        examples["predicted_probability_ad"] = fitted.predict_proba(assigned[FEATURES])[:,1]
        examples["illustrative_prediction_difference_pp"] = 100*(
            examples.predicted_probability_ad - examples.predicted_probability_no_ad)
        examples_frames.append(examples.assign(model=name))
    return model, pd.DataFrame(evaluation), pd.concat(importance_frames,ignore_index=True), pd.concat(examples_frames,ignore_index=True)


def draw_tree(model, path, label):
    names = model.named_steps["preprocess"].get_feature_names_out()
    tree = model.named_steps["tree"]
    fig, ax = plt.subplots(figsize=(19, 9))
    fig.patch.set_facecolor("#f7fafc")
    plot_tree(tree, feature_names=names, class_names=["No order", "Order"],
              filled=True, rounded=True, proportion=True, precision=3, fontsize=10,
              impurity=True, ax=ax)
    ax.set_title("Decision tree: conversion prediction | " + label,
                 fontweight="bold", fontsize=19, pad=25, loc="left")
    fig.text(.05, .035, "Trained with channel, customer segment and assigned-ad only. Leaf values are estimated class proportions; not proof of causal lift.",
             fontsize=12, color="#40516b")
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def draw_summary(projections, evaluation, path, label):
    base = projections.loc[projections.scenario == "Base"].sort_values("budget_inr")
    lower = projections.loc[projections.scenario == "Conservative"].sort_values("budget_inr")
    upper = projections.loc[projections.scenario == "Optimistic"].sort_values("budget_inr")
    fig, axs = plt.subplots(2, 1, figsize=(10, 8.4), height_ratios=[2.05, 1.0])
    fig.patch.set_facecolor("#f8fafc")
    fig.subplots_adjust(left=.20, right=.96, top=.82, bottom=.14, hspace=.80)
    fig.text(.065,.96,"MARKETING ANALYTICS  /  BUSINESS CASE STUDY",fontsize=11,
             fontweight="bold",color="#0f766e")
    fig.text(.065,.91,"What if we change the advertising budget?",fontsize=23,
             fontweight="bold",color="#11243c")
    fig.text(.065,.865,label+"  •  Scenario assumptions, not a guaranteed forecast.",
             fontsize=11,color="#475569")
    if not str(base.iloc[0].anchor_data_sufficiency).startswith("passes"):
        fig.text(.065,.835,"Sparse anchor: results are illustrative only; do not make budget decisions.",fontsize=10,color="#b45309")
    ax=axs[0]
    x=base.budget_inr/100000
    y=base.incremental_profit_inr/100000
    ax.fill_between(x, lower.incremental_profit_inr/100000,
                   upper.incremental_profit_inr/100000, color="#7dd3c3",alpha=.32,
                   label="Sensitivity: assumed response stress")
    ax.plot(x, y, color="#087f78", linewidth=2.8,marker="o",label="Base scenario")
    ax.plot(x,base.base_anchor_profit_low_inr/100000,color="#64748b",ls="--",lw=1.3,label="Conditional bootstrap anchor limits")
    ax.plot(x,base.base_anchor_profit_high_inr/100000,color="#64748b",ls="--",lw=1.3)
    ax.axhline(0,color="#9aaabd",lw=1)
    ax.set_title("01  /  Projected incremental contribution profit",loc="left",fontweight="bold",fontsize=14,pad=11)
    ax.set_ylabel("Profit (INR lakh)")
    ax.set_xlabel("Budget (INR lakh)")
    ax.set_xticks(x,[f"{v:.2f}" for v in x])
    ax.legend(loc="upper left",frameon=False,fontsize=9)
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    for a in axs:
        a.set_facecolor("#f8fafc")
        for s in ["top","right"]:a.spines[s].set_visible(False)
    ax=axs[1]
    if evaluation is None:
        ax.axis("off")
        ax.text(0,.72,"02  /  Conversion prediction",weight="bold",fontsize=14,transform=ax.transAxes)
        ax.text(0,.35,"Models not run: insufficient outcomes for a reliable held-out evaluation.",
                fontsize=12,transform=ax.transAxes)
    else:
        rows=evaluation.set_index("model")
        model_order=["Prior-only baseline","Decision tree","Random forest"]
        scores=rows.loc[model_order,"roc_auc"].tolist()
        ax.barh(range(3),scores,color=["#94a3b8","#087f78","#2563eb"],height=.57)
        ax.set_yticks(range(3),model_order)
        ax.invert_yaxis()
        ax.set_xlim(0,1.02);ax.set_xlabel("Held-out ROC-AUC (0.50 = random ranking)")
        for yy,s in enumerate(scores):ax.text(s+.02,yy,f"{s:.3f}",va="center",fontsize=12,fontweight="bold")
        ax.axvline(.5,color="#b3bdc7",ls=":",lw=1)
        ax.set_title("02  /  Does the model rank likely converters?",loc="left",fontweight="bold",fontsize=14,pad=9)
        ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    fig.text(.065,.05,"Interpretation: both models predict conversion, not ad-caused sales. Validate budgets in new randomized tests.",
             fontsize=10,color="#475569")
    fig.savefig(path,dpi=170,facecolor=fig.get_facecolor(),bbox_inches="tight")
    plt.close(fig)


def write_report(projections, metrics, importance, examples, path, label, model_error=None):
    b=projections.loc[projections.scenario=="Base"].sort_values("budget_inr")
    lines=["# Budget scenarios, decision tree & random forest",f"**Data mode:** {label}",
           "", "## What does a higher or lower budget imply?", 
           "These are assumption-based incremental revenue and contribution-profit projections at a fixed channel mix.",
           "Response scales linearly up to observed spend and with a power elasticity above it. The stress scenarios alter",
           "the base revenue estimate, while the bootstrap limits separately propagate uncertainty in the original experiment.",
           "Neither range is a future prediction interval or a guarantee. No optimum or recommended purchase is identified.",
           f"Anchor data check: {b.iloc[0].anchor_data_sufficiency}. Sparse anchors do not support actionable budget decisions.",
           "", "| Budget (INR) | Base extra revenue | Base contribution profit | Stress profit range | Above observed spend? |",
           "|--:|--:|--:|--:|:--|"]
    for _,r in b.iterrows():
        p=projections[projections.budget_inr==r.budget_inr].set_index("scenario")
        lines.append(f"| {r.budget_inr:,.0f} | {r.incremental_revenue_inr:,.0f} | {r.incremental_profit_inr:,.0f} | {p.loc['Conservative','incremental_profit_inr']:,.0f} to {p.loc['Optimistic','incremental_profit_inr']:,.0f} | {'Yes' if r.extrapolated_beyond_observed_spend else 'No'} |")
    lines.extend(["","## Can a decision tree or random forest predict conversion?",
                  "Predictive features: pre-treatment channel and customer segment plus randomized ad assignment.",
                  "Customer IDs, revenue, ad spend and outcomes are excluded from model inputs. The one-hot encoder",
                  "and both bounded tree models fit only the training data; the untouched held-out test set is shared.",
                  "Random Forest averages the probabilities of many bootstrapped trees and random feature subsets.",
                  "Both models are compared with a training-prior baseline. Conversion is uncommon, so accuracy can be misleading.",
                  "ROC-AUC evaluates ranking; average precision focuses on positive outcomes; Brier score measures probability error."])
    if metrics is None:
        lines.extend(["",f"Skipped: {model_error}"])
    else:
        lines.extend(["","| Model | ROC-AUC ↑ | Average precision ↑ | Brier ↓ | Accuracy at 0.5 |","|---|---:|---:|---:|---:|"])
        for _,r in metrics.iterrows():
            lines.append(f"| {r.model} | {r.roc_auc:.4f} | {r.average_precision:.4f} | {r.brier_score:.5f} | {r.accuracy_at_0_5:.3%} |")
        lines.extend(["",f"Train size: {int(metrics.iloc[0].train_customers):,}; test size: {int(metrics.iloc[0].test_customers):,}.",
                    "Accuracy does not establish predictive utility. Neither classifier can replace the randomized treatment-effect estimate.",
                    "Consult the exported feature importances and segment probability comparisons as model diagnostics, not causal benefit scores."])
    lines.extend(["","## Practical next step","Choose a manageable new budget test using business constraints; randomize at each spend level and record marginal costs,",
                 "audience mix, repeat purchases, margins and experiment overlap. A time series of real campaigns would be needed for a validated temporal forecast.",
                 "Use a new out-of-time test before deploying the conversion classifier. This tool never places ads or changes campaign budgets."])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Local randomized-experiment CSV; omit for synthetic demo")
    p.add_argument("--output",type=Path)
    p.add_argument("--n-per-channel",type=int,default=20000)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--replicates",type=int,default=1200)
    p.add_argument("--margin",type=float,default=MARGIN)
    p.add_argument("--budget",type=float,action="append",help="Scenario budget INR, repeat as needed (max 3x observed)")
    p.add_argument("--elasticity",type=float,default=.8)
    p.add_argument("--stress",type=float,default=.2)
    p.add_argument("--test-size",type=float,default=.25)
    p.add_argument("--max-depth",type=int,default=3)
    p.add_argument("--min-leaf-fraction",type=float,default=.02)
    p.add_argument("--n-estimators",type=int,default=200)
    a=p.parse_args()
    if a.replicates < 100:
        p.error("at least 100 bootstrap replicates")
    output=a.output or Path("business_outputs" if a.input else "outputs")
    output.mkdir(parents=True,exist_ok=True)
    label="User-provided experiment (not independently validated)" if a.input else "Synthetic randomized-holdout demo"
    df=pd.read_csv(a.input) if a.input else simulate(a.n_per_channel,a.seed)
    validate(df)
    estimates=analyze(df,a.margin,a.replicates,a.seed)
    spend=estimates.loc[estimates.channel=='Overall','ad_spend_inr'].iloc[0]
    if not (1<=a.max_depth<=5 and .1<=a.test_size<=.5 and 0<a.min_leaf_fraction<=.5 and 10<=a.n_estimators<=500):
        p.error("depth 1–5, leaf fraction >0 to .5, test fraction .1–.5, forest trees 10–500")
    projections=forecast(estimates,a.budget or [spend*x for x in (.75,1,1.25,1.5)],
                         a.margin,a.elasticity,a.stress)
    projections.to_csv(output/"budget_forecast.csv",index=False,float_format="%.8f")
    metrics=importance=examples=None
    model_error=None
    # Remove previous *known generated* model outputs if no reliable new model can run.
    # A fresh output folder is recommended for business datasets; never copy raw inputs.
    model_files=["conversion_model_metrics.csv","conversion_model_importance.csv",
                 "conversion_segment_probabilities.csv","conversion_decision_tree.png"]
    try:
        model,metrics,importance,examples=train_tree(df,a.seed,a.test_size,a.max_depth,a.min_leaf_fraction,a.n_estimators)
    except ValueError as exc:
        model_error=str(exc)
        for name in model_files:
            (output/name).unlink(missing_ok=True)
    if metrics is not None:
        metrics.to_csv(output/model_files[0],index=False,float_format="%.8f")
        importance.to_csv(output/model_files[1],index=False,float_format="%.8f")
        examples.to_csv(output/model_files[2],index=False,float_format="%.8f")
        draw_tree(model,output/model_files[3],label)
    draw_summary(projections,metrics,output/"forecast_tree_dashboard.png",label)
    write_report(projections,metrics,importance,examples,output/"forecast_tree_report.md",label,model_error)
    print(projections.loc[projections.scenario=="Base",["budget_inr","incremental_revenue_inr","incremental_profit_inr","marketing_roi"]].to_string(index=False))
    print(metrics.to_string(index=False) if metrics is not None else f"Model skipped: {model_error}")

if __name__=="__main__":
    main()
