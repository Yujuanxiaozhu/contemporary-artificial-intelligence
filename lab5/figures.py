"""Render report figures from measured results. Give paths to FandolSong and FandolHei."""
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
navy,teal,rust,gray="#193657","#08786d","#ba562b","#64748b"
plt.rcParams.update({"font.size":11,"text.color":navy,"xtick.color":navy,"ytick.color":navy,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#a1afba","axes.axisbelow":True})
def export(name):
    plt.savefig(out/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.045)
    plt.close()

fig,ax=plt.subplots(figsize=(9.3,2.36))
ax.set(xlim=(0,10),ylim=(0,3))
ax.axis("off")
def box(x,y,w,s,color,fill):
    ax.add_patch(FancyBboxPatch((x,y-.4),w,.8,boxstyle="round,pad=0.02,rounding_size=.08",
                                facecolor=fill,edgecolor=color,lw=1.2))
    ax.text(x+w/2,y,s,color=color,fontproperties=hei,fontsize=12,ha="center",va="center")
def arrow(x,y,u,v):
    ax.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",color=gray,lw=1.25))
for y,name in [(2.36,"文本"),(1.10,"图像")]:
    box(.07,y,1.95,name+"编码器\n冻结 CLIP",navy,"#eef3fa")
    arrow(2.04,y,2.52,y)
    box(2.55,y,1.83,"独立投影\n512 → 128",teal,"#e7f5f2")
    arrow(4.40,y,5.05,1.73)
box(5.08,1.73,1.54,"拼接\n256 维",navy,"#eef3fa")
arrow(6.65,1.73,7.04,1.73)
box(7.08,1.73,1.13,"三类\n得分",navy,"#eef3fa")
arrow(8.24,1.73,8.62,1.73)
box(8.65,1.73,1.26,"中性\n+0.35",rust,"#fff3e8")
ax.text(5,.18,"消融时将一支投影置零，保持其余参数和决策规则不变",fontproperties=song,fontsize=12,ha="center")
export("flow")

rows=list(csv.DictReader((out/"cv_metrics.csv").open()))
fig,ax=plt.subplots(figsize=(8.1,3.2))
methods=["text","image","equal","gate","weighted","concat","plus70","plus35"]
names=["纯文本","纯图像","等权融合","动态门控","加权门控","图文拼接","中性 +0.70","中性 +0.35"]
for i,k in enumerate(methods):
    a=np.array([float(r["macro"])*100 for r in rows if r["method"]==k and r["mask"]=="full"])
    color=rust if k=="plus35" else teal if k=="concat" else navy
    ax.plot([a.min(),a.max()],[i,i],color="#bfccd5",lw=1.4)
    ax.scatter(a,np.full(5,i),facecolors="white",edgecolors=color,s=28,zorder=3)
    ax.scatter(a.mean(),i,marker="D",color=color,s=40,zorder=4)
    ax.text(68.4,i,f"{a.mean():.2f}",color=color,ha="right",va="center")
ax.set_yticks(range(8),names,fontproperties=song,fontsize=12)
ax.set(xlim=(53,68.7),ylim=(7.55,-.55),xticks=range(54,68,2))
ax.tick_params(axis="y",length=0,pad=9)
ax.grid(axis="x",color="#e6ebf0")
ax.set_xlabel("Macro-F1 (%)")
export("fold_plot")

audit=json.loads((out/"cv_audit.json").read_text())
fig,axs=plt.subplots(1,2,figsize=(8.3,3.17))
for ax,k,title in zip(axs,["concat",audit["winner"]],["普通拼接","拼接与中性偏置"]):
    a=np.array(audit["matrix"][k])
    rates=a/a.sum(1,keepdims=True)
    ax.imshow(rates,cmap="Blues",vmin=0,vmax=1)
    for i,j in np.ndindex(3,3):
        ax.text(j,i,f"{a[i,j]}\n{rates[i,j]*100:.1f}%",ha="center",va="center",
                fontsize=11,color="white" if rates[i,j]>.51 else navy)
    cats=["负面","中性","正面"]
    ax.set_xticks(range(3),cats,fontproperties=song,fontsize=12)
    ax.set_yticks(range(3),cats,fontproperties=song,fontsize=12)
    ax.set_title(title,fontproperties=hei,fontsize=13,pad=9)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
export("matrix")
