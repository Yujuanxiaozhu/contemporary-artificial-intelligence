"""Run predeclared five-fold study. No outer-fold early stopping."""
import sys,json
import numpy as np
import torch
from folds import assignment
from train import fit,stats,save,SEEDS,MODES
from prepare import OUT,LABELS

BIAS={"plus35":.35,"plus70":.70}
METHODS=MODES+list(BIAS)
MASKS=["full","text_only","image_only","shuffle"]


def train(mode,x,y,seed):
    return fit(mode,.001,.1,seed,x,y,epochs=16)[0]


@torch.no_grad()
def gate_features(net,x):
    a,b=net.text(x[:,0]).relu(),net.image(x[:,1]).relu()
    return a,b,net.gate(torch.cat([a,b],1)).sigmoid()


@torch.no_grad()
def prob(logits,method):
    return (logits+logits.new_tensor([0,BIAS.get(method,0),0])).softmax(1)


def metric(y,p):
    m=stats(y,p)
    tp=int(((p==1)&(y==1)).sum())
    return dict(**m,precision=tp/max(1,int((p==1).sum())),recall=tp/int((y==1).sum()))


def run(cache):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows,y,folds=assignment()
    data=np.load(cache)
    assert [r["guid"] for r in rows]==data["ids"].tolist()
    x=torch.from_numpy(data["features"])
    assert x.shape==(4511,2,512) and torch.isfinite(x).all()
    yt=torch.from_numpy(y).long()
    fold_metrics,raw,gate_rows,preds=[],[],[],[]
    for fold in range(1,6):
        tr,va=np.where(folds!=fold)[0],np.where(folds==fold)[0]
        tx,ty,vx,vy=x[tr],yt[tr],x[va],y[va]
        shuffled=vx.clone()
        shuffled[:,1]=vx[np.random.default_rng(42+fold).permutation(len(va)),1]
        columns={}
        for mode in MODES:
            scores={}
            gates=[]
            for seed in SEEDS:
                net=train(mode,tx,ty,seed)
                with torch.no_grad():
                    logits=net(vx)
                    raw.append(dict(fold=fold,mode=mode,seed=seed,**metric(vy,logits.argmax(1).numpy())))
                    for mask in (MASKS if mode in MODES[2:] else ["full"]):
                        z=logits if mask=="full" else net(shuffled) if mask=="shuffle" else net(vx,mask)
                        for method in ([mode,*BIAS] if mode=="concat" else [mode]):
                            scores.setdefault((method,mask),[]).append(prob(z,method))
                    if mode=="gate":
                        a,b,g=gate_features(net,vx)
                        q=gate_features(net,tx)[2].mean()
                        gates.append(g[:,0])
                        fixed=net.classifier(q*a+(1-q)*b)
                        scores.setdefault(("static","full"),[]).append(prob(fixed,"static"))
                        gate_rows.append(dict(fold=fold,seed=seed,train_mean=q.item(),val_mean=g.mean().item(),
                            sd=g.std(unbiased=False).item(),p05=g.quantile(.05).item(),p95=g.quantile(.95).item()))
            if gates:
                columns["alpha"]=torch.stack(gates).mean(0).numpy()
            for (method,mask),parts in scores.items():
                p=torch.stack(parts).mean(0).argmax(1).numpy()
                columns[method if mask=="full" else method+"_"+mask]=p
                fold_metrics.append(dict(fold=fold,method=method,mask=mask,**metric(vy,p)))
        preds.extend(dict(guid=rows[i]["guid"],fold=fold,truth=y[i],short=rows[i]["short"],
                          **{k:v[j] for k,v in columns.items()}) for j,i in enumerate(va))
        save("cv_predictions.csv",preds)
        save("cv_metrics.csv",fold_metrics)
        save("cv_runs.csv",raw)
        save("gate.csv",gate_rows)
        print("Fold",fold,"done",len(raw),"fits",len(preds),"OOF",flush=True)
    summary=[]
    for method in METHODS+["static"]:
        group=[r for r in fold_metrics if r["method"]==method and r["mask"]=="full"]
        means={key:float(np.mean([r[key] for r in group])) for key in ("acc","macro",*LABELS,"precision","recall")}
        summary.append(dict(method=method,**means,sd=float(np.std([r["macro"] for r in group]))))
    save("cv_summary.csv",summary)
    eligible=[s for s in summary if s["method"] in METHODS[2:] and s["acc"]>=summary[2]["acc"]-.01]
    winner=max(eligible,key=lambda s:(s["macro"],s["acc"]))["method"]
    report={"winner":winner,"eligible":[s["method"] for s in eligible],"folds":5,"seeds":SEEDS}
    print(report,flush=True)
    test=[]
    for seed in SEEDS:
        net=train("concat" if winner in BIAS else winner,x[:4000],yt,seed)
        with torch.no_grad():
            test.append(prob(net(x[4000:]),winner))
    result=torch.stack(test).mean(0).argmax(1).numpy()
    report["test_counts"]=np.bincount(result,minlength=3).tolist()
    (OUT/"selection.json").write_text(json.dumps(report,indent=2))
    save("cv_test.txt",[dict(guid=r["guid"],tag=LABELS[v]) for r,v in zip(rows[4000:],result)])
    print("Finished",report,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
