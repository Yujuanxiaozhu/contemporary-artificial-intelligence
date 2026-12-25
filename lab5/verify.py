"""Check test IDs, split, trial counts and validation metrics independently."""
import csv, json, sys
from collections import Counter
from zipfile import ZipFile
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from prepare import LABELS, OUT


def read(name):
    with (OUT/name).open() as fp:
        return list(csv.DictReader(fp))


def check(path):
    with ZipFile(path) as z:
        lines = z.read("project5/test_without_label.txt").decode().splitlines()
        assert lines[0]=="guid,tag"
        assert all(line.endswith(",null") for line in lines[1:])
    pred = read("test_without_label.txt")
    assert list(pred[0])==["guid","tag"] and len(pred)==511
    assert [r["guid"]+",null" for r in pred]==lines[1:]
    assert all(r["tag"] in LABELS and len(r)==2 for r in pred)
    split = read("split.csv")
    assert len(set(r["guid"] for r in split))==4511
    train,val = [[r for r in split if r["split"]==k] for k in ("train","val")]
    assert not {r["group"] for r in train} & {r["group"] for r in val}
    trials=read("trials.csv")
    assert len({tuple(r[k] for k in ["mode","lr","drop","seed"]) for r in trials})==len(trials)==72
    for s in read("summary.csv"):
        runs=[r for r in trials if all(r[k]==s[k] for k in ["mode","lr","drop"])]
        assert len(runs)==3
        for key in ["acc","macro",*LABELS]:
            assert np.isclose(float(s[key]),np.mean([float(r[key]) for r in runs]))
    v=read("validation.csv")
    assert [(r["guid"],r["tag"]) for r in val]==[(r["guid"],r["truth"]) for r in v]
    analysis=json.loads((OUT/"analysis.json").read_text())
    y=[r["truth"] for r in v]
    for name,metrics in analysis["validation"].items():
        p=[r[name] for r in v]
        assert np.isclose(accuracy_score(y,p),metrics["acc"])
        assert np.isclose(f1_score(y,p,average="macro"),metrics["macro"])
        if name==analysis["winner"]:
            assert confusion_matrix(y,p,labels=LABELS).tolist()==analysis["matrix"]
    print("PASS",len(trials),"runs,",len(val),"validation rows,",len(pred),"test rows",Counter(r["tag"] for r in pred))


if __name__=="__main__":
    check(sys.argv[1])
