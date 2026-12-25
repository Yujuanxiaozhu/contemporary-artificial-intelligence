"""Cross-fitted neutral detector plus polarity head; independent of nested hyperparameters."""
import sys
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from prepare import LABELS,OUT
from train import save
from folds import assignment
from crossval import metric
from nested import kernel,train,infer,sub,predict
from views import views

CUTS=(.20,.24,.28,.32,.36,.40)


def local(k,y):
    # Stable ordering gives deterministic behavior at the 12th neighbor.
    top=np.argsort(-k,axis=1,kind="stable")[:,:12]
    freq=np.eye(3)[y[top]].mean(1)
    sim=np.take_along_axis(k,top,axis=1)
    return np.column_stack((freq,sim[:,0],sim.mean(1)))


def expert(t,v,prob,y,tr,va,masks=False):
    a,b=sub(t,tr,tr),sub(v,tr,tr)
    u,w=sub(t,va,tr),sub(v,va,tr)
    fits=[train(k,y[tr],reg) for k,reg in
          [(a,.5),(b,.5),(kernel(a,b,0),.5),(kernel(a,b,1.5),2.)]]
    def features(q,r,p):
        add=kernel(q,r,0)
        joint=kernel(q,r,1.5)
        s=[infer(k,fit) for k,fit in zip((q,r,add,joint),fits)]
        gap=np.abs(s[0]-s[1])
        evidence=np.column_stack([*s,p,local(q,y[tr]),local(r,y[tr]),local(joint,y[tr]),gap,
                                  np.argmax(s[0],1)==np.argmax(s[1],1)])
        return evidence
    result={"both":features(u,w,prob[va])}
    if masks:
        # Missing expert and its neighbors will be imputed at the meta-training mean.
        result["text_only"]=features(u,np.broadcast_to(b.mean(0),w.shape),prob[va])
        result["image_only"]=features(np.broadcast_to(a.mean(0),u.shape),w,np.zeros_like(prob[va]))
    return result


def learn(z,y):
    def binary(x,target):
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500)).fit(x,target)
    i=y!=1
    return binary(z,y==1),binary(z[i],y[i]==2)


def decide(scores,cut=.28):
    return np.where(scores[:,0]>=cut,1,np.where(scores[:,1]>=.5,2,0))


def fold(t,v,prob,y,groups,tr,va,diagnose=True):
    z=np.empty((len(tr),34))
    for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=305).split(tr,y[tr],groups[tr]):
        assert set(groups[tr[a]]).isdisjoint(groups[tr[b]])
        z[b]=expert(t,v,prob,y,tr[a],tr[b])["both"]
    features=expert(t,v,prob,y,tr,va,masks=diagnose)
    mean=z.mean(0)
    if diagnose:
        for name,missing in [("text_only",np.r_[3:6,20:25,30:34]),("image_only",np.r_[0:3,12:20,30:34])]:
            features[name][:,missing]=mean[missing]
    models=learn(z,y[tr])
    def estimate(models,x):
        return np.column_stack([m.predict_proba(x)[:,1] for m in models])
    scores=estimate(models,features["both"])
    pred={"cascade":decide(scores)}
    if diagnose:
        for cut in CUTS:
            pred[f"cut{cut:.2f}"]=decide(scores,cut)
        for name in ("text_only","image_only"):
            pred[name]=decide(estimate(models,features[name]))
        for name,cols in [("no_neighbors",np.r_[0:15,30:34]),("no_gap",np.r_[0:30]),
                          ("experts",np.r_[0:12])]:
            pred[name]=decide(estimate(learn(z[:,cols],y[tr]),features["both"][:,cols]))
        pred["fixed25"]=predict(features["both"][:,9:12],.25)
        pred["fixed0"]=predict(features["both"][:,9:12],0)
        flat=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500)).fit(z,y[tr])
        pred["flat"]=flat.predict(features["both"])
    return pred,scores


def run(archive,work):
    rows,y,folds=assignment()
    ids=[r["guid"] for r in rows]
    groups=np.array([r["group"] for r in rows[:4000]])
    vs,prob=views(archive,work,ids)
    t,v=vs["all"]
    del vs
    metrics,records=[],[]
    for j in range(1,6):
        tr,va=np.where(folds!=j)[0],np.where(folds==j)[0]
        pred,scores=fold(t,v,prob,y,groups,tr,va)
        for k,p in pred.items():
            metrics.append(dict(fold=j,method=k,**metric(y[va],p)))
        records.extend(dict(guid=ids[i],fold=j,truth=y[i],short=rows[i]["short"],p_neutral=scores[n,0],
                       p_pos_cond=scores[n,1],**{k:p[n] for k,p in pred.items()}) for n,i in enumerate(va))
        save("cascade_oof.csv",records)
        save("cascade_folds.csv",metrics)
        print(j,metric(y[va],pred["cascade"]),flush=True)
    summary=[]
    for k in pred:
        part=[r for r in metrics if r["method"]==k]
        summary.append(dict(method=k,**{f:np.mean([r[f] for r in part]) for f in part[0] if f not in ("fold","method")},
                            sd=np.std([r["macro"] for r in part])))
    save("cascade_summary.csv",summary)
    final,scores=fold(t,v,prob,y,groups,np.arange(4000),np.arange(4000,len(ids)),False)
    p=final["cascade"]
    save("cascade_scores.csv",[dict(guid=i,p_neutral=r[0],p_pos_cond=r[1]) for i,r in zip(ids[4000:],scores)])
    lines=["guid,tag"]+[i+","+LABELS[c] for i,c in zip(ids[4000:],p)]
    (OUT/"cascade_test.txt").write_bytes(("\n".join(lines)+"\n").encode())
    print("full",np.bincount(p))


if __name__=="__main__":
    with threadpool_limits(limits=4):
        run(*sys.argv[1:])
