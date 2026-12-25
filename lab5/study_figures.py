"""Figures for the final report: python study_figures.py Song.otf Hei.otf."""
import csv,json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

out=Path("results")
song,hei=[FontProperties(fname=s) for s in sys.argv[1:3]]
ink,blue,green,rust="#172f49","#3467a0","#087966","#b64c24"
plt.rcParams.update({"font.size":11,"text.color":ink,"xtick.color":ink,"ytick.color":ink,
 "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
 "axes.edgecolor":"#94a6ba","axes.axisbelow":True})
def export(name):
    plt.savefig(out/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.06)
    plt.close()
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))
def box(x,y,w,s,color,fill):
    ax.add_patch(FancyBboxPatch((x,y-.46),w,.92,boxstyle="round,pad=0.02,rounding_size=.09",
                                facecolor=fill,edgecolor=color,lw=1.15))
    ax.text(x+w/2,y,s,color=color,fontproperties=hei,fontsize=12,ha="center",va="center")
def arrow(x,y,u,v):
    ax.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",color=ink,lw=1.2))
fig,ax=plt.subplots(figsize=(10,2.7))
ax.set(xlim=(0,11),ylim=(0,3.45))
ax.axis("off")
for y,s in [(2.73,"文本与情感\n字符片段"),(1.19,"两种 CLIP\n图像特征")]:
    box(.06,y,1.85,s,blue,"#eff5ff")
    arrow(1.94,y,2.46,1.96)
box(2.49,1.96,1.83,"四路核岭\n折外得分",green,"#e9f7f4")
arrow(4.36,1.96,4.93,1.96)
box(4.96,1.96,1.84,"近邻与分歧\n共 34 维",green,"#e9f7f4")
arrow(6.84,1.96,7.35,1.96)
box(7.38,1.96,1.58,"中性概率\n阈值 0.28",rust,"#fff5ed")
for y,s in [(2.73,"中性"),(1.19,"区分正负")]:
    arrow(8.98,1.96,9.52,y)
    box(9.54,y,1.39,s,ink,"#f0f3f9")
ax.text(5.5,.18,"每个外层训练集再分三折，第二层只学习第一层对未见样本的预测",fontproperties=song,ha="center",fontsize=12)
export("architecture")

audit=json.loads((out/"cascade_audit.json").read_text())
fig,axs=plt.subplots(1,2,figsize=(8.6,3.36))
for ax,k,title in zip(axs,["old_plus35","cascade"],["拼接与中性偏置","两阶段分类"]):
    a=np.array(audit["matrix"][k])
    rates=a/a.sum(1,keepdims=True)
    ax.imshow(rates,cmap="Blues",vmin=0,vmax=1)
    for i,j in np.ndindex(3,3):
        ax.text(j,i,f"{a[i,j]}\n{rates[i,j]*100:.1f}%",ha="center",va="center",
                fontsize=12,color="white" if rates[i,j]>.51 else ink)
    cats=["负面","中性","正面"]
    ax.set_xticks(range(3),cats,fontproperties=song,fontsize=12)
    ax.set_yticks(range(3),cats,fontproperties=song,fontsize=12)
    ax.set_title(title,fontproperties=hei,fontsize=13,pad=9)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
export("confusion")

folds=read("outer_metrics.csv")+read("cascade_folds.csv")
fig,axs=plt.subplots(1,3,figsize=(10,2.95))
for ax,k,title in zip(axs,["acc","macro","neutral"],["准确率（%）","宏平均 F1（%）","中性 F1（%）"]):
    a,b=[np.array([float(r[k])*100 for r in folds if r["method"]==m]) for m in ("old_plus35","cascade")]
    for i,(before,after) in enumerate(zip(a,b)):
        ax.plot([before,after],[i,i],color="#a1b5c9",lw=2)
    ax.scatter(a,range(5),s=44,facecolor="white",edgecolor=blue,linewidths=1.6,zorder=3)
    ax.scatter(b,range(5),s=44,color=green,zorder=4)
    ax.set_yticks(range(5),["第一折","第二折","第三折","第四折","第五折"] if ax==axs[0] else [""]*5,fontproperties=song,fontsize=12)
    ax.set_title(title,fontproperties=hei,fontsize=13)
    ax.tick_params(axis="y",length=0,pad=5)
    ax.set_ylim(4.5,-.5)
    ax.grid(axis="x",color="#e4ebf2")
    ax.margins(x=.12)
fig.tight_layout()
export("pair_folds")

cuts=[r for r in read("cascade_summary.csv") if r["method"].startswith("cut")]
x=[float(r["method"][3:]) for r in cuts]
fig,axs=plt.subplots(1,2,figsize=(9.6,3.18))
for ax,items in zip(axs,[[("precision","中性精确率",blue),("recall","中性召回率",rust),("neutral","中性 F1",green)],
                         [("acc","准确率",blue),("macro","宏平均 F1",green)]]):
    for k,label,color in items:
        ax.plot(x,[float(r[k])*100 for r in cuts],lw=1.65,marker="o",ms=4,label=label,color=color)
    ax.set_xticks(x)
    ax.axvline(.28,ls="--",lw=1,color="#8797aa")
    ax.grid(axis="y",color="#e4ebf2")
    ax.legend(prop=song,loc="lower center",bbox_to_anchor=(.5,1.0),ncol=len(items),frameon=False,
              handlelength=1,columnspacing=.9,handletextpad=.3)
    ax.set_xlabel("中性阈值",fontproperties=song,fontsize=12)
fig.tight_layout()
export("cut_sweep")
