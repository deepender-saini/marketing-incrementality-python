"""Render a simple, reproducible infographic for the default synthetic case."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
OUT=Path(__file__).resolve().parent/"outputs"
r=pd.read_csv(OUT/"incrementality_results.csv").set_index("channel")
o=r.loc["Overall"]
paper="#FBFAF7"; ink="#172A36"; muted="#526771"; teal="#087F8C"; red="#B65E38"; gray="#D8E3E0"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink})
f=plt.figure(figsize=(11,13.75),facecolor=paper)
def t(x,y,s,size=15,color=ink,weight="normal",**kw):
    f.text(x,y,s,fontsize=size,color=color,weight=weight,**kw)
def line(y):
    f.add_artist(Line2D([.065,.935],[y,y],transform=f.transFigure,color=gray,lw=1))
def box(x,y,w,h,color):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.006,rounding_size=.009",transform=f.transFigure,facecolor=color,edgecolor="none"))
def lakh(n): return f"₹{n/100000:.2f}L"
t(.065,.958,"MARKETING ANALYTICS  /  BUSINESS CASE STUDY",13,teal,"bold")
t(.065,.903,"Is advertising worth",40,ink,"bold")
t(.065,.849,"the money?",40,ink,"bold")
t(.065,.807,"A hypothetical company tests its ads on 60,000 synthetic customers.",15,muted)
line(.777)
t(.065,.739,"01",25,teal,"bold")
t(.13,.74,"Did the ads create more sales?",23,ink,"bold")
t(.13,.708,"30,000 customers in each group. Only one group received ads.",14,muted)
ax=f.add_axes([.25,.58,.62,.109],facecolor=paper)
ax.barh([1,0],[o.control_orders,o.treatment_orders],color=[gray,teal],height=.56)
for y,v in zip([1,0],[o.control_orders,o.treatment_orders]):
    ax.text(v+35,y,f"{int(v):,} orders",va="center",fontsize=16,weight="bold",color=ink)
ax.set_yticks([1,0],["Without ads","With ads"],fontsize=14)
ax.set_xlim(0,2850); ax.set_xticks([]); ax.tick_params(axis="y",length=0); ax.spines[:].set_visible(False)
t(.13,.548,f"+{int(o.incremental_orders):,} additional orders",23,teal,"bold")
t(.13,.520,f"{lakh(o.incremental_revenue_inr)} additional sales revenue.",15,muted)
line(.492)
t(.065,.454,"02",25,teal,"bold")
t(.13,.455,"Did the business make money?",23,ink,"bold")
box(.125,.344,.365,.079,"#E9F1EF");box(.535,.344,.365,.079,"#E9F1EF")
t(.145,.383,f"₹{o.incremental_roas:.2f}",28,teal,"bold");t(.145,.358,"extra revenue per ₹1 spent",13)
t(.555,.383,f"₹{o.marketing_roi:.2f}",28,teal,"bold");t(.555,.358,"extra profit per ₹1 spent*",13)
t(.13,.313,f"{lakh(o.incremental_profit_inr)} total contribution profit after {lakh(o.ad_spend_inr)} in ad spend.",14,ink,"bold")
t(.13,.292,"*Assumes a 42% contribution margin. Estimated marketing ROI: 98.52%.",12,muted)
line(.265)
t(.065,.230,"03",25,teal,"bold")
t(.13,.231,"Which ads should the company test next?",22,ink,"bold")
t(.13,.198,"Channel",12,muted,"bold");t(.44,.198,"Profit per ₹1 spent*",12,muted,"bold");t(.73,.198,"Next step",12,muted,"bold")
for y,name,action in zip([.165,.129,.093],["Social","Search","Display"],["Test more spend","Test more spend","Retest first"]):
    row=r.loc[name];v=row.marketing_roi;c=teal if v>0 else red
    t(.13,y,name,16,ink,"bold");t(.44,y,f"{'+' if v>=0 else '−'}₹{abs(v):.2f}",17,c,"bold");t(.73,y,action,14,c,"bold")
t(.13,.068,"Display's 95% confidence interval crosses zero; losses are not conclusive.",11.5,muted)
line(.052)
t(.065,.027,"DEEPENDER SAINI  •  NumPy / Pandas / SciPy / Matplotlib",10.5,muted)
t(.935,.027,"Synthetic Data | Python Case Study",10.5,muted,ha="right")
f.savefig(OUT/"marketing_case_study.png",dpi=120,facecolor=paper)
plt.close(f)
