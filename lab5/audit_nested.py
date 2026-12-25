"""Cross-check predictions against the original manifests and resample paired groups."""
import sys,json,csv,io
from zipfile import ZipFile
import numpy as np
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score,recall_score,precision_score
from prepare import OUT,LABELS
from check_cv import read
from paired import macro


def check(archive):
    with ZipFile(archive) as z:
        truth={r["guid"]:LABELS.index(r["tag"]) for r in csv.DictReader(io.StringIO(z.read("project5/train.txt").decode()))}
        test=z.read("project5/test_without_label.txt")
    rows=read("nested_oof.csv")
    group={r["guid"]:r["group"] for r in read("split.csv")}
    assert len(rows)==4000 and set(truth)=={r["guid"] for r in rows}
    folds=np.array([int(r["fold"]) for r in rows])
    g=np.array([group[r["guid"]] for r in rows])
    assert len(set(zip(folds,g)))==len(set(g))==3840
    y=np.array([truth[r["guid"]] for r in rows])
    col=lambda k:np.array([int(r[k]) for r in rows])
    assert (y==col("truth")).all()
    outer=read("outer_metrics.csv")
    methods=[r["method"] for r in read("nested_summary.csv")]
    assert len(outer)==len(methods)*5
    for r in outer:
        i=folds==int(r["fold"])
        p=col(r["method"])[i]
        v=y[i]
        actual=[accuracy_score(v,p),f1_score(v,p,average="macro"),*f1_score(v,p,average=None),
                precision_score(v,p,average=None)[1],recall_score(v,p,average=None)[1]]
        assert np.allclose(actual,[float(r[k]) for k in ["acc","macro",*LABELS,"precision","recall"]])
    for row in read("nested_summary.csv"):
        sub=[r for r in outer if r["method"]==row["method"]]
        for k in ("acc","macro",*LABELS,"precision","recall"):
            assert np.isclose(float(row[k]),np.mean([float(r[k]) for r in sub]))
    search=read("inner_search.csv")
    for r in read("inner_selected.csv"):
        subset=[a for a in search if a["outer"]==r["outer"]]
        assert len({(a["gamma"],a["ridge"],a["offset"]) for a in subset})==len(subset)==54
        floor=max(float(a["acc"]) for a in subset)-.005
        assert max([a for a in subset if float(a["acc"])>=floor-1e-12],
                   key=lambda a:tuple(map(float,[a["macro"],a["acc"],a["neutral"]])))==r
    predicted=(OUT/"nested_test.txt").read_bytes()
    original=predicted
    for label in LABELS:
        original=original.replace(b","+label.encode()+b"\n",b",null\n")
    assert original==test and len(predicted.splitlines())==512
    offset=float(next(r for r in read("inner_selected.csv") if r["outer"]=="0")["offset"])
    for line,score in zip(read("nested_test.txt"),read("nested_test_scores.csv")):
        assert line["guid"]==score["guid"]
        assert line["tag"]==LABELS[np.argmax(np.array([float(score[k]) for k in LABELS])+[0,offset,0])]
    matrix={k:confusion_matrix(y,col(k)).tolist() for k in methods}
    rng=np.random.default_rng(2026)
    pairs=["nested","old_plus35","old_concat","tuned_0.0","zero_bias"]
    # Resample groups inside each fixed outer fold. Compute joint sampling distribution.
    estimates=[]
    for fold in range(1,6):
        ix=np.where(folds==fold)[0]
        _,index=np.unique(g[ix],return_inverse=True)
        n=int(index.max())+1
        counts=np.zeros((n,len(pairs),3,3),dtype=np.int16)
        for j,key in enumerate(pairs):
            np.add.at(counts,(index,j,y[ix],col(key)[ix]),1)
        draws=[]
        for _ in range(40):
            m=counts[rng.integers(n,size=(50,n))].sum(1)
            draws.append(np.stack([np.trace(m,axis1=-2,axis2=-1)/m.sum((-1,-2)),macro(m),
                       2*m[:,:,1,1]/np.maximum(1,m[:,:,1,:].sum(-1)+m[:,:,:,1].sum(-1))],axis=2))
        estimates.append(np.concatenate(draws))
    avg=np.mean(estimates,axis=0)
    result={"matrix":matrix,"paired":{},"short":{}}
    p=col("nested")
    for j,key in enumerate(pairs[1:],1):
        q=col(key)
        result["paired"][key]=dict(fixed=int(((q!=y)&(p==y)).sum()),lost=int(((q==y)&(p!=y)).sum()),
            intervals=np.quantile(avg[:,0]-avg[:,j],[.025,.975],axis=0).tolist())
    for flag in (0,1):
        ix=col("short")==flag
        result["short"][str(flag)]={k:int((col(k)[ix]==y[ix]).sum()) for k in ["old_plus35","text","nested"]}
        result["short"][str(flag)]["n"]=int(ix.sum())
    result["test"]={k:sum(r["tag"]==k for r in read("nested_test.txt")) for k in LABELS}
    (OUT/"nested_audit.json").write_text(json.dumps(result,indent=2))
    print("PASS",len(search),"configs",len(outer),"outer evaluations",result["test"])


if __name__=="__main__":
    check(sys.argv[1])
