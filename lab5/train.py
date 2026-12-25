"""Tune six heads on a fixed split. Train the selected fusion on all 4000 rows."""
import csv, itertools, json, sys
import numpy as np
import torch
from model import Head
from prepare import LABELS, OUT

MODES = ["text","image","concat","equal","gate","weighted"]
SEEDS = [42,43,44]


def stats(y, pred):
    matrix = np.bincount(3*y+pred,minlength=9).reshape(3,3)
    f = 2*matrix.diagonal()/np.maximum(1,matrix.sum(0)+matrix.sum(1))
    return dict(acc=float((y==pred).mean()), macro=float(f.mean()), **dict(zip(LABELS,f.tolist())))


def save(name, rows):
    with (OUT/name).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fit(mode, lr, drop, seed, x, y, vx=None, vy=None, epochs=40):
    torch.manual_seed(seed)
    net = Head(mode,drop)
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0.01)
    weights = y.bincount().float().rsqrt() if mode=="weighted" else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    best, at = -1, 0
    for epoch in range(1,epochs+1):
        net.train()
        for ix in torch.randperm(len(y)).split(256):
            loss = criterion(net(x[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if vx is None:
            continue
        with torch.no_grad():
            score = stats(vy,net.eval()(vx).argmax(1).numpy())["macro"]
        if score > best:
            best, at = score, epoch
            state = {k:v.clone() for k,v in net.state_dict().items()}
        if epoch-at>=7:
            break
    if vx is not None:
        net.load_state_dict(state)
    return net.eval(), at


def main(cache):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with (OUT/"split.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    data = np.load(cache)
    assert data["ids"].tolist()==[r["guid"] for r in rows]
    x = torch.from_numpy(data["features"])
    assert x.shape==(4511,2,512) and torch.isfinite(x).all()
    y = torch.tensor([LABELS.index(r["tag"]) for r in rows if r["split"]!="test"])
    tr,va,te = [np.array([i for i,r in enumerate(rows) if r["split"]==s]) for s in ("train","val","test")]
    tx,ty,vx,vy = x[tr],y[tr],x[va],y[va].numpy()
    trials, summary, selected, predictions = [], [], {}, {}
    for mode in MODES:
        configs = []
        for lr,drop in itertools.product([0.001,0.0003],[0.1,0.3]):
            metrics, nets, epochs = [], [], []
            for seed in SEEDS:
                net, at = fit(mode,lr,drop,seed,tx,ty,vx,vy)
                score = stats(vy,net(vx).detach().argmax(1).numpy())
                trials.append(dict(mode=mode,lr=lr,drop=drop,seed=seed,epoch=at,**score))
                metrics.append(score)
                nets.append(net)
                epochs.append(at)
            avg = {k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
            std = float(np.std([m["macro"] for m in metrics]))
            configs.append((dict(mode=mode,lr=lr,drop=drop,params=sum(p.numel() for p in net.parameters()),
                                 std=std,**avg),nets,epochs))
        cfg,nets,epochs = max(configs,key=lambda c:c[0]["macro"])
        summary.append(cfg)
        selected[mode]=(nets,epochs)
        save("trials.csv",trials)
        save("summary.csv",summary)
        print(cfg, epochs, flush=True)
        predictions[mode]=ensemble(nets,vx)
    winner=max(summary[2:],key=lambda c:c["macro"])
    mode=winner["mode"]
    nets,epochs=selected[mode]
    for mask in ["text_only","image_only"]:
        predictions[mask]=ensemble(nets,vx,mask)
    shuffled=vx.clone()
    shuffled[:,1]=vx[np.random.default_rng(42).permutation(len(va)),1]
    predictions["shuffled"]=ensemble(nets,shuffled)
    save("validation.csv",[dict(guid=rows[i]["guid"],truth=LABELS[vy[j]],short=rows[i]["short"],
                                 **{k:LABELS[p[j]] for k,p in predictions.items()}) for j,i in enumerate(va)])
    short=np.array([rows[i]["short"]=="1" for i in va])
    report=dict(winner=mode,epochs=epochs,validation={k:stats(vy,p) for k,p in predictions.items()})
    for key,ix in [("short",short),("long",~short)]:
        correct=predictions[mode][ix]==vy[ix]
        baseline=predictions["text"][ix]==vy[ix]
        report[key]=dict(n=int(ix.sum()),fixed=int((correct&~baseline).sum()),lost=int((~correct&baseline).sum()))
    report["matrix"] = np.bincount(3*vy+predictions[mode],minlength=9).reshape(3,3).tolist()
    (OUT/"analysis.json").write_text(json.dumps(report,indent=2))
    final = [fit(mode,winner["lr"],winner["drop"],seed,x[:len(y)],y,epochs=n)[0]
             for seed,n in zip(SEEDS,epochs)]
    pred = ensemble(final,x[te])
    save("test_without_label.txt",[dict(guid=rows[i]["guid"],tag=LABELS[j]) for i,j in zip(te,pred)])
    print("Final",mode,epochs,np.bincount(pred))


@torch.no_grad()
def ensemble(nets,x,mask=None):
    return torch.stack([net(x,mask).softmax(1) for net in nets]).mean(0).argmax(1).numpy()


if __name__=="__main__":
    main(sys.argv[1])
