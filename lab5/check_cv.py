"""Independent sklearn audit of five-fold predictions and diagnostics."""
import csv, json, sys
from zipfile import ZipFile
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from prepare import OUT,LABELS


def read(name):
    with (OUT/name).open() as fp:
        return list(csv.DictReader(fp))


def main(path):
    split={r["guid"]:r for r in read("split.csv")}
    records=read("cv_predictions.csv")
    with ZipFile(path) as z:
        original=dict(line.split(",") for line in z.read("project5/train.txt").decode().splitlines()[1:])
        test=z.read("project5/test_without_label.txt").decode().splitlines()
    assert len(records)==4000 and set(original)=={r["guid"] for r in records}
    fold=np.array([int(r["fold"]) for r in records])
    truth=np.array([LABELS.index(original[r["guid"]]) for r in records])
    assert all(v==int(r["truth"]) for v,r in zip(truth,records))
    groups=np.array([split[r["guid"]]["group"] for r in records])
    assert len(set(zip(groups,fold)))==len(set(groups))==3840
    runs=read("cv_runs.csv")
    assert len(runs)==len({(r["fold"],r["mode"],r["seed"]) for r in runs})==90
    metrics=read("cv_metrics.csv")
    assert len(metrics)==len({(r["fold"],r["method"],r["mask"]) for r in metrics})==135
    for r in metrics:
        ix=fold==int(r["fold"])
        key=r["method"]+("_"+r["mask"] if r["mask"]!="full" else "")
        p=np.array([int(row[key]) for row in records])[ix]
        y=truth[ix]
        assert np.isclose(accuracy_score(y,p),float(r["acc"]))
        assert np.isclose(f1_score(y,p,average="macro"),float(r["macro"]))
        assert np.allclose(f1_score(y,p,average=None),[float(r[k]) for k in LABELS])
    s={r["method"]:r for r in read("cv_summary.csv")}
    for k,row in s.items():
        v=[r for r in metrics if r["method"]==k and r["mask"]=="full"]
        assert len(v)==5
        for a in ("macro","acc",*LABELS,"precision","recall"):
            assert np.isclose(np.mean([float(r[a]) for r in v]),float(row[a]))
    eligible=[k for k in s if k not in ("text","image","static") and float(s[k]["acc"])>=float(s["concat"]["acc"])-.01]
    win=max(eligible,key=lambda k:(float(s[k]["macro"]),float(s[k]["acc"])))
    info=json.loads((OUT/"selection.json").read_text())
    assert win==info["winner"]
    out=read("cv_test.txt")
    assert len(out)==511 and list(out[0])==["guid","tag"]
    assert [r["guid"]+",null" for r in out]==test[1:]
    assert np.bincount([LABELS.index(r["tag"]) for r in out],minlength=3).tolist()==info["test_counts"]
    def column(k):
        return np.array([int(r[k]) for r in records])
    def matrix(k):
        return confusion_matrix(truth,column(k)).tolist()
    result={"matrix":{k:matrix(k) for k in s},"winner":win}
    short=column("short")==1
    for name,ix in [("short",short),("other",~short)]:
        a=column("text")[ix]==truth[ix]
        b=column(win)[ix]==truth[ix]
        result[name]=[int(v) for v in (ix.sum(),a.sum(),b.sum(),(~a&b).sum(),(a&~b).sum())]
    for mask in ("full","text_only","image_only","shuffle"):
        v=[r for r in metrics if r["method"]==win and r["mask"]==mask]
        result[mask]={k:np.mean([float(r[k]) for r in v]) for k in ("acc","macro","neutral")}
    alpha=np.array([float(r["alpha"]) for r in records])
    result["alpha"]={}
    for name,ix in [("short",short),("other",~short),("all",np.ones(len(short),dtype=bool))]:
        result["alpha"][name]=[float(alpha[ix].mean()),*np.quantile(alpha[ix],[.05,.95]).tolist()]
    result["gate_changes"]=int((column("gate")!=column("static")).sum())
    (OUT/"cv_audit.json").write_text(json.dumps(result,indent=2))
    print("PASS: 90 runs, 135 fold/condition metrics, 4000 unique predictions, 511 test rows",win)


if __name__=="__main__":
    main(sys.argv[1])
