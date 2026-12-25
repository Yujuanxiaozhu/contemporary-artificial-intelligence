"""Feature maps are label-free and computed per example; kernels are sliced before fitting."""
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import HashingVectorizer
from prepare import decode,records


def cosine(x):
    z=x.astype(np.float64)
    z/=np.maximum(1e-12,np.linalg.norm(z,axis=1,keepdims=True))
    return (z@z.T).astype(np.float32)


def views(archive,work,ids):
    def load(name):
        f=np.load(Path(work)/(name+".npz"))
        assert f["ids"].tolist()==ids
        return f
    base=load("features")["features"]
    large=load("large")["features"]
    social=load("social")
    assert base.shape==(4511,2,512) and large.shape==(4511,2,768)
    with ZipFile(archive) as z:
        texts=[decode(z.read(path+".txt"))[0] for _,_,path in records(z)]
    chars=HashingVectorizer(analyzer="char",ngram_range=(3,5),n_features=2**18,
                            alternate_sign=False,dtype=np.float32).transform(texts)
    c=(chars@chars.T).toarray()
    # Distances avoid an almost constant cosine caused by the large shared CLS component.
    dist=cdist(social["hidden"],social["hidden"],"sqeuclidean")
    h=np.exp(-dist/.01).astype(np.float32)
    p=cosine(social["prob"])
    bt,bi=cosine(base[:,0]),cosine(base[:,1])
    lt,li=cosine(large[:,0]),cosine(large[:,1])
    t=.35*bt+.65*lt
    v=.35*bi+.65*li
    enriched=.55*t+.20*h+.15*p+.10*c
    return {"base":(bt,bi),"dual":(t,v),"social":((.55*t+.20*h+.15*p)/.90,v),
            "all":(enriched,v)},social["prob"]
