"""Local-only Cardiff NLP sentiment encoder. No labels are passed to either encoder."""
import sys,hashlib,json,csv
from pathlib import Path
from zipfile import ZipFile
import torch
import numpy as np
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast
from prepare import records,decode,LABELS,OUT

CHECKSUM="4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae"


def clean(text):
    return " ".join("@user" if s.startswith("@") and len(s)>1 else "http"
                    if s.startswith("http") else s for s in text.split())


@torch.inference_mode()
def run(archive,path,dest):
    with (Path(path)/"pytorch_model.bin").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==CHECKSUM
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=RobertaForSequenceClassification.from_pretrained(path,local_files_only=True,
            weights_only=True,attn_implementation="eager").to(device).eval()
    tok=RobertaTokenizerFast.from_pretrained(path,local_files_only=True)
    assert list(net.config.id2label.values())==LABELS
    ids,txt=[],[]
    with ZipFile(archive) as z:
        for key,_,base in records(z):
            ids.append(key)
            txt.append(clean(decode(z.read(base+".txt"))[0]))
    with (OUT/"split.csv").open() as f:
        assert ids==[r["guid"] for r in csv.DictReader(f)]
    hidden,probs=[],[]
    for i in range(0,len(ids),32):
        batch=tok(txt[i:i+32],return_tensors="pt",padding=True,truncation=True,max_length=128).to(device)
        y=net(**batch,output_hidden_states=True)
        hidden.append(y.hidden_states[-4][:,0].cpu().numpy())
        probs.append(y.logits.softmax(-1).cpu().numpy())
        if i%640==0:print(device,i,hidden[-1].shape,flush=True)
    h,p=np.concatenate(hidden),np.concatenate(probs)
    assert np.isfinite(h).all() and np.allclose(p.sum(1),1)
    np.savez(dest,ids=ids,hidden=h,prob=p)
    print("OK",h.shape,p.shape)


if __name__=="__main__":
    run(*sys.argv[1:])
