"""Nested, grouped multi-view kernel ridge study. See nested_protocol.md."""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from prepare import LABELS,OUT
from folds import assignment
from train import save
from check_cv import read
from crossval import metric
from views import views

INTER=[0.,.5,1.5]
RIDGE=[.1,.5,2.]
OFFSET=[0.,.05,.10,.15,.20,.25]


def kernel(t,v,g):
    return (t+v+g*t*v)/(2+g)


def train(k,y,lam):
    # Fit an unpenalized intercept jointly by solving the normal equations.
    a=k.astype(np.float64,order="F")
    a.flat[::len(a)+1]+=lam
    out=np.column_stack((np.eye(3)[y],np.ones(len(y))))
    w=solve(a,out,assume_a="pos",overwrite_a=True,check_finite=False)
    intercept=w[:,:3].sum(0)/w[:,3].sum()
    return w[:,:3]-w[:,3:]*intercept,intercept


def infer(k,fit):
    alpha,b=fit
    return k@alpha+b


def predict(scores,offset):
    return (scores+np.array([0.,offset,0.])).argmax(1)


def select(rows):
    floor=max(r["acc"] for r in rows)-.005
    return max((r for r in rows if r["acc"]>=floor-1e-12),
               key=lambda r:(r["macro"],r["acc"],r["neutral"]))


def sub(k,i,j):
    return k[np.ix_(i,j)]


def tune(kernels,idx,y,groups,fold):
    split=list(StratifiedGroupKFold(3,shuffle=True,random_state=305).split(idx,y[idx],groups[idx]))
    for a,b in split:
        assert not set(groups[idx[a]]) & set(groups[idx[b]])
    trial=[]
    for g,k in kernels.items():
        oof=np.zeros((len(RIDGE),len(idx),3))
        for a,b in split:
            train_k=sub(k,idx[a],idx[a])
            val_k=sub(k,idx[b],idx[a])
            for j,l in enumerate(RIDGE):
                oof[j,b]=infer(val_k,train(train_k,y[idx[a]],l))
        for logits,l in zip(oof,RIDGE):
            for d in OFFSET:
                trial.append(dict(outer=fold,gamma=g,ridge=l,offset=d,**metric(y[idx],predict(logits,d))))
    return trial


def evaluate(vs,kernels,tr,va,trial,y):
    choice=select(trial)
    g,l,d=[choice[key] for key in ("gamma","ridge","offset")]
    t,v=vs["all"]
    k=kernels[g]
    fitted=train(sub(k,tr,tr),y[tr],l)
    scores=infer(sub(k,va,tr),fitted)
    result={"nested":predict(scores,d),"zero_bias":predict(scores,0)}
    # Use the training mean embedding for a missing view; never borrow validation features.
    tv,vv=sub(t,va,tr),sub(v,va,tr)
    tm=sub(t,tr,tr).mean(0,keepdims=True)
    vm=sub(v,tr,tr).mean(0,keepdims=True)
    result["mask_image"]=predict(infer(kernel(tv,vm,g),fitted),d)
    result["mask_text"]=predict(infer(kernel(tm,vv,g),fitted),d)
    def separate(key,K,lam=l,bias=d):
        reg=train(sub(K,tr,tr),y[tr],lam)
        result[key]=predict(infer(sub(K,va,tr),reg),bias)
    separate("text",t)
    separate("image",v)
    for key in ("base","dual","social","all"):
        separate(key,kernel(*vs[key],0))
    for strength in INTER:
        params=select([r for r in trial if r["gamma"]==strength])
        separate("tuned_"+str(strength),kernels[strength],params["ridge"],params["offset"])
    return result


def main(archive,work):
    start=time.time()
    rows,y,folds=assignment()
    ids=[r["guid"] for r in rows]
    groups=np.array([r["group"] for r in rows[:4000]])
    vs,probs=views(archive,work,ids)
    print("Kernels ready",round(time.time()-start,1),flush=True)
    kernels={g:kernel(*vs["all"],g) for g in INTER}
    baseline={r["guid"]:r for r in read("cv_predictions.csv")}
    all_trials,metrics,records,chosen=[],[],[],[]
    for fold in range(1,6):
        tr,va=np.where(folds!=fold)[0],np.where(folds==fold)[0]
        trial=tune(kernels,tr,y,groups,fold)
        all_trials.extend(trial)
        best=select(trial)
        chosen.append(best)
        pred=evaluate(vs,kernels,tr,va,trial,y)
        pred["sentiment_only"]=probs[va].argmax(1)
        for i in va:
            r=baseline[ids[i]]
            assert int(r["fold"])==fold and int(r["truth"])==y[i]
        for key in ("concat","plus35","gate"):
            pred["old_"+key]=np.array([int(baseline[ids[i]][key]) for i in va])
        for key,p in pred.items():
            metrics.append(dict(fold=fold,method=key,**metric(y[va],p)))
        records.extend(dict(guid=ids[i],fold=fold,truth=y[i],short=rows[i]["short"],
                            **{key:p[j] for key,p in pred.items()}) for j,i in enumerate(va))
        save("nested_oof.csv",records)
        save("outer_metrics.csv",metrics)
        save("inner_search.csv",all_trials)
        print("Fold",fold,"config",best["gamma"],best["ridge"],best["offset"],
              "outer",metric(y[va],pred["nested"]),round(time.time()-start,1),flush=True)
    summary=[]
    for name in pred:
        m=[r for r in metrics if r["method"]==name]
        mean={k:float(np.mean([r[k] for r in m])) for k in m[0] if k not in ("fold","method")}
        summary.append(dict(method=name,**mean,sd=float(np.std([r["macro"] for r in m]))))
    save("nested_summary.csv",summary)
    idx=np.arange(4000)
    trial=tune(kernels,idx,y,groups,0)
    best=select(trial)
    chosen.append(best)
    save("inner_search.csv",all_trials+trial)
    save("inner_selected.csv",chosen)
    k=kernels[best["gamma"]]
    scores=infer(k[4000:,:4000],train(k[:4000,:4000],y,best["ridge"]))
    test=predict(scores,best["offset"])
    save("nested_test_scores.csv",[dict(guid=guid,**dict(zip(LABELS,s))) for guid,s in zip(ids[4000:],scores)])
    original=Path(work)/"nested_export.txt"
    lines=["guid,tag"]+[f"{i},{LABELS[v]}" for i,v in zip(ids[4000:],test)]
    (OUT/"nested_test.txt").write_bytes(("\n".join(lines)+"\n").encode())
    print("Full training",best,np.bincount(test),round(time.time()-start,1),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main(*sys.argv[1:])
