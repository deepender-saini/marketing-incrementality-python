"""Render a single editorial-style infographic (default synthetic case)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent/"outputs"
r=pd.read_csv(OUT/"incrementality_results.csv").set_index("channel")
o=r.loc["Overall"]
paper="#FBFAF7"; ink="#172A36"; muted="#5B7078"; teal="#087F8C"; blue="#414D73"; red="#B65E38"; gray="#CFDAD9"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink})
f=plt.figure(figsize=(11,13.75),facecolor=paper)
def t(x,y,s,size=15,color=ink,weight="normal",**kw):
    f.text(x,y,s,fontsize=size,color=color,weight=weight,**kw)
def line(y):
    f.add_artist(Line2D([.065,.935],[y,y],transform=f.transFigure,color=gray,lw=1))
t(.065,.958,"FIELD NOTES   /   BUSINESS ANALYTICS WITH PYTHON",13,teal,"bold")
t(.065,.900,"What did the advertising",37,ink,"bold")
t(.065,.850,"actually do for the business?",37,ink,"bold")
t(.065,.813,"Hypothetical company brief • 60,000 synthetic customers • randomized holdout",13,muted)
line(.783)
t(.065,.747,"01",22,teal,"bold")
t(.125,.748,"How many sales would occur without ads?",20,ink,"bold")
t(.125,.715,"Compare 30,000 ad-assigned customers with 30,000 no-ad customers.",13,muted)
ax=f.add_axes([.26,.602,.61,.088],facecolor=paper)
ax.barh([1,0],[o.attributed_roas,o.incremental_roas],color=[gray,teal],height=.55)
for y,v in zip([1,0],[o.attributed_roas,o.incremental_roas]):
    ax.text(v+.45,y,f"{v:.2f}×",va="center",fontsize=17,weight="bold",color=ink)
ax.set_yticks([1,0],["Naive ROAS","Incremental ROAS"],fontsize=12)
ax.set_xlim(0,34); ax.set_xticks([]); ax.tick_params(axis="y",length=0)
ax.spines[:].set_visible(False)
t(.125,.572,"343 extra orders  |  ₹8.74 lakh incremental revenue",17,teal,"bold")
line(.545)
t(.065,.508,"02",22,teal,"bold")
t(.125,.509,"Does the company actually earn a profit?",20,ink,"bold")
t(.125,.475,"Contribution from extra sales minus advertising spend (42% assumed margin).",13,muted)
for x,value,label,color in [(.125,"₹3.67L","incremental contribution",ink),(.43,"− ₹1.85L","advertising spend",red),(.73,"= ₹1.82L","incremental profit",teal)]:
    t(x,.417,value,25,color,"bold");t(x,.393,label,11,muted)
t(.125,.345,"98.52% ROI",23,teal,"bold")
t(.385,.350,"95% bootstrap interval: 24.90% to 171.32%",13,muted)
line(.317)
t(.065,.280,"03",22,teal,"bold")
t(.125,.281,"Where should the next marketing rupee go?",20,ink,"bold")
ax=f.add_axes([.20,.122,.73,.125],facecolor=paper)
for y,(name,row),c in zip([2,1,0],r.loc[["Search","Social","Display"]].iterrows(),[teal,teal,red]):
    p=row.marketing_roi*100; lo=row.marketing_roi_ci_low*100; hi=row.marketing_roi_ci_high*100
    ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt="o",ms=7,color=c,capsize=4,lw=2)
ax.axvline(0,ls="--",color=muted,lw=1);ax.set_yticks([2,1,0],["Search","Social","Display"],fontsize=12)
ax.set_xticks([-200,-100,0,100,200,300,400]);ax.set_xlim(-245,400);ax.set_ylim(-.5,2.5)
ax.set_xlabel("Incremental marketing ROI (%) • 95% bootstrap confidence intervals",fontsize=11,color=muted)
ax.tick_params(axis="x",labelsize=10,colors=muted);ax.tick_params(axis="y",length=0)
ax.spines[:].set_visible(False);ax.grid(axis="x",color=gray,alpha=.6);ax.set_axisbelow(True)
t(.065,.080,"ACTION",12,teal,"bold")
t(.165,.080,"Test controlled scale-ups on Search/Social; retest Display before cutting.",13)
line(.060)
t(.065,.035,"DEEPENDER SAINI   •   NumPy / Pandas / SciPy / Matplotlib",11,muted)
t(.935,.035,"Independent AI-assisted simulation",10,muted,ha="right")
f.savefig(OUT/"marketing_case_study.png",dpi=120,facecolor=paper)
plt.close(f)
