"""Cache ordered CLIP embeddings. Only load the verified official checkpoint."""
import csv, hashlib, io, json, sys, time
from pathlib import Path
from zipfile import ZipFile
import clip
import numpy as np
import torch
from PIL import Image
from prepare import OUT, decode, records

DIGEST = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


@torch.inference_mode()
def run(archive, weights, cache, variant="base"):
    assert variant in ("base","large")
    digest=DIGEST if variant=="base" else "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
    with open(weights, "rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == digest
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, process = clip.load(weights, device=device, jit=False)
    model.eval()
    print(device, torch.cuda.get_device_name() if device=="cuda" else "CPU", flush=True)
    ids, features, lengths = [], [], []
    start = time.time()
    with ZipFile(archive) as z:
        items = list(records(z))
        for i in range(0,len(items),32):
            images, texts = [], []
            for guid, _, base in items[i:i+32]:
                ids.append(guid)
                with Image.open(io.BytesIO(z.read(base+".jpg"))) as im:
                    images.append(process(im.convert("RGB")))
                text = decode(z.read(base+".txt"))[0]
                texts.append(text)
                lengths.append(len(clip.clip._tokenizer.encode(text)))
            tokens = clip.tokenize(texts, truncate=True).to(device)
            x = torch.stack([model.encode_text(tokens), model.encode_image(torch.stack(images).to(device))],1)
            x = torch.nn.functional.normalize(x.float(),dim=-1).cpu().numpy()
            assert np.isfinite(x).all()
            features.append(x)
            if i%320 == 0:
                print(len(ids),x.shape,round(time.time()-start,1),flush=True)
    with (OUT/"split.csv").open() as fp:
        assert ids == [r["guid"] for r in csv.DictReader(fp)]
    np.savez(cache, features=np.concatenate(features), ids=ids)
    info = dict(weights=digest, n=len(ids), truncated=sum(n>75 for n in lengths), max_tokens=max(lengths),
                device=device, seconds=round(time.time()-start,2))
    print(info)
    (OUT/("encoder.json" if variant=="base" else "encoder_large.json")).write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    run(*sys.argv[1:])
