"""Verify the follow-up from the original labels; quantify paired differences."""
from zipfile import ZipFile
import csv,io,json,sys
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score,precision_score,recall_score
from prepare import OUT,LABELS
from check_cv import read
from paired import macro


def check(archive):
    with ZipFile(archive) as z:
        truth={r["guid"]:LABELS.index(r["tag"]) for r in csv.DictReader(io.StringIO(z.read("project5/train.txt").decode()))}
        test=z.read("project5/test_without_label.txt")
    raw=read("cascade_oof.csv")
    other={r["guid"]:r for r in read("nested_oof.csv")}
    split={r["guid"]:r for r in read("split.csv")}
    assert len(raw)==len(other)==4000 and {r["guid"] for r in raw}==set(truth)
    for r in raw:
        ref=other[r["guid"]]
        assert r["fold"]==ref["fold"] and int(r["truth"])==truth[r["guid"]]
        for key in ("old_plus35","old_concat","nested","text","image","all"):
            r[key]=ref[key]
    col=lambda k:np.array([int(r[k]) for r in raw])
    y,f,p=col("truth"),col("fold"),col("cascade")
    group=np.array([split[r["guid"]]["group"] for r in raw])
    assert len(set(zip(group,f)))==len(set(group))==3840
    def decision(r):
        return 1 if float(r["p_neutral"])>=.28 else (2 if float(r["p_pos_cond"])>=.5 else 0)
    assert [decision(r) for r in raw]==p.tolist()
    metrics=read("cascade_folds.csv")
    for r in metrics:
        ix=f==int(r["fold"])
        a,b=y[ix],col(r["method"])[ix]
        assert np.allclose([accuracy_score(a,b),f1_score(a,b,average="macro"),*f1_score(a,b,average=None),
            precision_score(a,b,average=None,zero_division=0)[1],recall_score(a,b,average=None)[1]],
            [float(r[k]) for k in ("acc","macro",*LABELS,"precision","recall")])
    for row in read("cascade_summary.csv"):
        v=[r for r in metrics if r["method"]==row["method"]]
        assert len(v)==5
        for k in ("acc","macro",*LABELS,"precision","recall"):
            assert np.isclose(np.mean([float(r[k]) for r in v]),float(row[k]))
    pred=(OUT/"cascade_test.txt").read_bytes()
    for k in LABELS:
        pred=pred.replace(b","+k.encode()+b"\n",b",null\n")
    assert pred==test
    scores=read("cascade_scores.csv")
    assert len(scores)==511
    assert [(r["guid"],LABELS[decision(r)]) for r in scores]==[(r["guid"],r["tag"]) for r in read("cascade_test.txt")]
    keys=["cascade","old_plus35","nested","flat","no_neighbors","no_gap","fixed25","old_concat"]
    rng=np.random.default_rng(2026)
    draws=[]
    for j in range(1,6):
        ix=np.where(f==j)[0]
        _,ind=np.unique(group[ix],return_inverse=True)
        n=int(ind.max())+1
        counts=np.zeros((n,len(keys),3,3),dtype=np.int16)
        for a,k in enumerate(keys):
            np.add.at(counts,(ind,a,y[ix],col(k)[ix]),1)
        fold=[]
        for _ in range(40):
            m=counts[rng.integers(n,size=(50,n))].sum(1)
            fold.append(np.stack([np.trace(m,axis1=-2,axis2=-1)/m.sum((-1,-2)),macro(m),
                2*m[:,:,1,1]/np.maximum(1,m[:,:,1,:].sum(-1)+m[:,:,:,1].sum(-1))],axis=2))
        draws.append(np.concatenate(fold))
    means=np.mean(draws,axis=0)
    out=dict(matrix={k:confusion_matrix(y,col(k)).tolist() for k in keys},paired={},
             test=[sum(decision(r)==a for r in scores) for a in range(3)])
    blocked=(p==1)&(y!=1)
    polarity=np.array([2 if float(r["p_pos_cond"])>=.5 else 0 for r in raw])
    out["false_neutral"]=int(blocked.sum())
    out["correct_polarity_if_routed"]=int((blocked&(polarity==y)).sum())
    for a,k in enumerate(keys[1:],1):
        q=col(k)
        out["paired"][k]=dict(fixed=int(((p==y)&(q!=y)).sum()),lost=int(((p!=y)&(q==y)).sum()),
             intervals=np.quantile(means[:,0]-means[:,a],[.025,.975],axis=0).tolist())
    for flag in (0,1):
        ix=col("short")==flag
        out["short"+str(flag)]={k:int((col(k)[ix]==y[ix]).sum()) for k in ["old_plus35","text","cascade"]}
        out["short"+str(flag)]["n"]=int(ix.sum())
    (OUT/"cascade_audit.json").write_text(json.dumps(out,indent=2))
    print("PASS",len(metrics),"metrics",len(raw),"rows",out["test"])


if __name__=="__main__":
    check(sys.argv[1])
