"""Create a deterministic, group-disjoint five-fold assignment."""
import csv
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from prepare import OUT, LABELS
from train import save


def assignment():
    with (OUT/"split.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    assert all(r["tag"]=="null" for r in rows[4000:]) and len(rows)==4511
    y=np.array([LABELS.index(r["tag"]) for r in rows[:4000]])
    g=np.array([r["group"] for r in rows[:4000]])
    folds=np.full(len(y),-1)
    summary=[]
    for i,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(g,y,g),1):
        assert not set(g[tr]) & set(g[va]) and (folds[va]==-1).all()
        folds[va]=i
        counts=Counter(y[va])
        summary.append(dict(fold=i,train=len(tr),validation=len(va),groups=len(set(g[va])),
                            **{name:counts[j] for j,name in enumerate(LABELS)}))
    assert (folds>0).all()
    save("fold_sizes.csv",summary)
    return rows,y,folds


if __name__=="__main__":
    assignment()
    print((OUT/"fold_sizes.csv").read_text())
