"""Full224 at native resolution. Plot the same six estimates verified by the CPU run."""
import argparse
from pathlib import Path
import json
from aggregation import close, verified

HERE = Path(__file__).resolve().parent


def points():
    a = json.loads((HERE.parent/"results"/"aggregation.json").read_bytes())
    compared = json.loads(verified("cohorts/pair_audit.json").read_bytes())
    pooled = [json.loads(verified("cohorts/external.json").read_bytes())["ranking"]["all"]["Full224"],
              json.loads(verified("cohorts/replication.json").read_bytes())["primary"]["full224"]["pooled_auroc_pct"]]
    rows = []
    for name,p in zip(["stream","second"],pooled):
        within = a[name]["models"]["full224"]
        n = 2*a[name]["n_mixed"]
        for kind,record,key in [("Pooled",p,"pooled"),("Equal records",within["equal"],"equal_record"),
                                ("Equal pairs",within["pairs"],"same_record_pair_weighted")]:
            close(record["estimate"],compared[name]["full224"][key])
            lo,hi = record["ci95"]
            assert 0 <= lo < record["estimate"] < hi <= 100
            rows.append([n,kind,record["estimate"],lo,hi])
    return rows


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,"pdf.fonttype":42,
                         "axes.linewidth":.55,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(3.47,1.61))
    ax = fig.add_axes([.325,.18,.55,.79])
    ax.set_xlim(35,85)
    ax.set_ylim(-.56,6.22)
    ax.spines[:].set_visible(False)
    ax.set_xticks([40,50,60,70,80])
    ax.tick_params(axis="x",colors="#304055",pad=2)
    ax.set_yticks([])
    ax.grid(axis="x",color="#d7dfe5",linewidth=.45,zorder=0)
    ax.axvline(50,lw=.9,color="#53616f",ls=(0,(2,2)))
    ax.axhline(2.83,lw=.55,xmin=-.57,xmax=1.2,clip_on=False,color="#a8b1bb")
    for i,(n,kind,x,lo,hi) in enumerate(points()):
        y = [5.50,4.55,3.6,2.05,1.10,.15][i]
        color = "#114f7d" if i < 3 else "#ad4109"
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=color,capsize=2,lw=1.25,
                    marker="o" if i<3 else "s",markersize=4.1,markeredgewidth=.85,zorder=4)
        ax.text(33.6,y,kind,ha="right",va="center",color="#192534")
        ax.text(85.5,y,f"{x:.2f}",ha="left",va="center",weight="bold",color=color)
        if i%3==1:
            ax.text(8.8,y,f"n = {n}",ha="center",va="center",rotation=90,weight="bold",color=color,fontsize=7.2)
    ax.text(33.6,-1.08,"AUROC (%)",ha="right",va="center",weight="bold",color="#192534",fontsize=7.2)
    fig.savefig(out,dpi=240,metadata={"CreationDate":None,"ModDate":None} if out.suffix==".pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path,help="Output PDF or PNG")
    draw(p.parse_args().out)
