"""Download only fixed model assets and verify each file before use."""
from pathlib import Path
import hashlib,sys,subprocess

REVISION="3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
CARDIFF="https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/resolve/"+REVISION+"/"
FILES={
    "config.json":"d2fba19997da698157196ba16f5fcb30a97a7551cef6845a0f3d743ee19c6129",
    "vocab.json":"06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
    "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "special_tokens_map.json":"378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "pytorch_model.bin":"4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae"
}


def get(path,url,expected):
    path.parent.mkdir(exist_ok=True,parents=True)
    source=path if path.is_file() else path.with_suffix(".part")
    if source!=path:
        subprocess.run(["curl","-fsSL","--retry","3",url,"-o",str(source)],check=True)
    with source.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError(f"Unexpected hash: {source}")
    if source!=path:
        source.replace(path)
    print("Verified",path)


if __name__=="__main__":
    work=Path(sys.argv[1])
    for name,checksum in FILES.items():
        get(work/"roberta"/name,CARDIFF+name,checksum)
    for path,model,digest in [
        ("model.pt","ViT-B-32.pt","40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
        ("large.pt","ViT-L-14.pt","b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836")]:
        get(work/path,"https://openaipublic.azureedge.net/clip/models/"+digest+"/"+model,digest)
