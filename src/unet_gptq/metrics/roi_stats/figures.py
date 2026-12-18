"""De-identified exam and area views of the final ROI comparisons."""
import numpy as np
from .common import group, table, token


def draw(folder, bx, areas, overall):
    import matplotlib.pyplot as plt
    folder.mkdir()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.titlelocation":"left","axes.titleweight":"bold","axes.titlepad":12,
                         "font.size":10,"axes.labelcolor":"#253954","text.color":"#172f4b",
                         "xtick.color":"#354d68","ytick.color":"#354d68"})
    by=group(bx,"group")
    order=sorted(by,key=lambda g:np.mean([r["d"] for r in by[g]]))
    ids={g:f"E{i+1:02d}" for i,g in enumerate(order)}
    table(folder/"exam_legend.csv",[dict(alias=ids[g],exam=token(g),n_roi=len(by[g])) for g in order])
    colors=plt.get_cmap("tab20")(np.arange(len(order)))
    rng=np.random.default_rng(1)
    fig,(ax,dist)=plt.subplots(1,2,figsize=(12,7.5),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.105,right=.975,bottom=.15,top=.81,wspace=.20)
    fig.text(.045,.936,"W4 vs FP   /   Final ROI magnitude NMSE",fontsize=18,weight="bold")
    fig.text(.045,.889,"18 validation exams   ·   157 slices   ·   377 annotation boxes   ·   Positive differences indicate higher W4 error.")
    ax.set_title("Exam means and box counts")
    ax.axvspan(*[v*1e3 for v in overall["ci95"]],color="#dcebf8")
    ax.axvline(0,color="#637486",lw=.9)
    ax.axvline(overall["mean_delta_exam"]*1e3,color="#194674",lw=1.5,ls="--")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e2e9ef",lw=.6)
    for i,g in enumerate(order):
        v=np.mean([r["d"] for r in by[g]])*1e3
        color="#a74b2c" if v>0 else "#08776b"
        ax.plot([0,v],[i,i],color=color,lw=1.8)
        ax.scatter(v,i,s=43,c=color,zorder=3)
    ax.set_yticks(range(len(order)),[ids[g]+f"   ({len(by[g])})" for g in order],fontsize=9)
    ax.set_xlim(-.21,1.52)
    ax.set_xlabel("Exam mean difference  × 10³")
    dist.set_title("Individual boxes in the same exams")
    dist.grid(axis="y",color="#e2e9ef",lw=.6)
    dist.axvline(0,color="#637486",lw=.9)
    for i,g in enumerate(order):
        x=[r["d"]*1e3 for r in by[g]]
        dist.scatter(x,i+rng.uniform(-.26,.26,len(x)),color=colors[i],edgecolor="#405674",
                     linewidth=.4,alpha=.86,s=22)
    dist.set_yticks(range(len(order)),[ids[g] for g in order],fontsize=9)
    for panel in (ax,dist):
        panel.set_ylim(-.65,len(order)-.35)
        panel.tick_params(axis="y",length=0)
    dist.set_xlabel("Box difference  × 10³")
    fig.text(.045,.045,"Dashed line and blue band show the equal-exam mean and its exploratory 95% interval. Each exam has one vote.")
    fig.savefig(folder/"exam_effects.png",dpi=160)
    plt.close(fig)

    fig,(ax,summary)=plt.subplots(1,2,figsize=(12,6),gridspec_kw={"width_ratios":[1.65,1]})
    fig.subplots_adjust(left=.075,right=.97,bottom=.27,top=.78,wspace=.27)
    fig.text(.045,.92,"Box area and paired error",fontsize=18,weight="bold")
    fig.text(.045,.86,"W4 − FP   ·   Each marker is one annotation. The same exam can contribute to several area bins.")
    ax.set_title("All 377 boxes")
    ax.axhline(0,color="#657686",lw=1)
    for x in (6,10):
        ax.axvline(x,color="#8794a2",ls="--",lw=1)
    for i,g in enumerate(order):
        ax.scatter([np.log2(int(r["pixels"])) for r in by[g]],[r["d"]*1e3 for r in by[g]],
                   c=[colors[i]],s=22,edgecolors="#394659",linewidths=.4,alpha=.82,label=ids[g])
    ax.set_xlabel("log₂ of box area in pixels")
    ax.set_ylabel("Box difference  × 10³")
    ax.set_xticks(range(2,16,2))
    summary.set_title("Equal-exam means and 95% intervals")
    summary.axvline(0,color="#657686",lw=1)
    labels=[]
    for i,name in enumerate(("large","medium","small")):
        row=areas[name]
        lo,mid,hi=[float(row[k])*1e3 for k in ("ci95_low","mean_delta_exam","ci95_high")]
        summary.plot([lo,hi],[i,i],lw=2,color="#22608d")
        summary.scatter(mid,i,color="#0a486a",s=50)
        labels.append(f'{name.title()}\n{row["n_exam"]} exams')
    summary.set_yticks(range(3),labels)
    summary.tick_params(axis="y",length=0)
    summary.set_ylim(-.55,2.55)
    summary.set_xlabel("Exam mean difference  × 10³")
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",ncol=9,frameon=False,
               bbox_to_anchor=(.5,.069),fontsize=9,handletextpad=.1)
    fig.text(.045,.034,"Pixel area bins   ·   Small 1–64    /    Medium 65–1,024    /    Large ≥1,025. Area describes the annotation rectangle.")
    fig.savefig(folder/"area_effects.png",dpi=160)
    plt.close(fig)
    return ids
