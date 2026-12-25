"""Paired group bootstrap on fixed OOF predictions, conditional on the five fitted folds."""
import json
import numpy as np
from check_cv import read
from prepare import OUT

def macro(m):
    return (2*np.diagonal(m,axis1=-2,axis2=-1)/np.maximum(m.sum(-1)+m.sum(-2),1)).mean(-1)

def main():
    rows=read("cv_predictions.csv")
    groups={r["guid"]:r["group"] for r in read("split.csv")}
    rng=np.random.default_rng(2026)
    methods=["concat","plus35","gate","static","image"]
    estimates=[]
    for fold in range(1,6):
        sub=[r for r in rows if int(r["fold"])==fold]
        _,ix=np.unique([groups[r["guid"]] for r in sub],return_inverse=True)
        n=int(ix.max())+1
        counts=np.zeros((n,len(methods),3,3),dtype=np.int16)
        for i,r in zip(ix,sub):
            for j,k in enumerate(methods):
                counts[i,j,int(r["truth"]),int(r[k])]+=1
        estimates.append(np.vstack([macro(counts[rng.integers(n,size=(50,n))].sum(1)) for _ in range(40)]))
    avg=np.mean(estimates,axis=0)
    result={}
    for a,b in [("plus35","concat"),("gate","static"),("plus35","image")]:
        delta=avg[:,methods.index(a)]-avg[:,methods.index(b)]
        changes=[r for r in rows if r[a]!=r[b]]
        result[a+"-"+b]=dict(percentiles=np.quantile(delta,[.025,.975]).tolist(),changed=len(changes),
            fixed=sum(r[a]==r["truth"] for r in changes),lost=sum(r[b]==r["truth"] for r in changes))
    for s in ("1","0"):
        sub=[r for r in rows if r["short"]==s]
        result["short_"+s]=[len(sub)]+[sum(r[k]==r["truth"] for r in sub) for k in ("text","concat","plus35")]
    print(result)
    (OUT/"paired.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
