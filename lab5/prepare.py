"""Audit the original archive and freeze a grouped validation split."""
import csv, hashlib, io, json, re, sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from PIL import Image

OUT = Path("results")
LABELS = ["negative", "neutral", "positive"]


def decode(b):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return b.decode(encoding).strip(), encoding
        except UnicodeDecodeError:
            pass
    return b.decode("gb18030", errors="replace").strip(), "fallback"


def records(z):
    for name in ("train", "test_without_label"):
        stream = io.StringIO(z.read(f"project5/{name}.txt").decode())
        for guid, tag in csv.reader(list(stream)[1:]):
            yield guid, tag, f"project5/data/{guid}"


def main(path):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    OUT.mkdir(exist_ok=True)
    parent = {}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners, rows, enc, collisions = {}, [], Counter(), [set(), set()]
    train_keys = [set(), set()]
    with ZipFile(path) as z:
        for guid, tag, base in records(z):
            assert guid not in parent and tag in LABELS + ["null"]
            parent[guid] = guid
            raw, jpg = (z.read(base+ext) for ext in (".txt", ".jpg"))
            text, encoding = decode(raw)
            enc[encoding] += 1
            with Image.open(io.BytesIO(jpg)) as im:
                im.convert("RGB").load()
            assert text
            short = len(re.sub(r"https?://\S+|@\w+", "", text).split()) <= 5
            rows.append([guid, tag, encoding, text.count("\ufffd"), int(short)])
            for j, data in enumerate((raw, jpg)):
                key = (j, hashlib.sha256(data).digest())
                if tag == "null":
                    if key in train_keys[j]:
                        collisions[j].add(key)
                else:
                    train_keys[j].add(key)
                    parent[root(guid)] = root(owners.setdefault(key, guid))
    y = np.array([r[1] for r in rows if r[1] != "null"])
    groups = np.array([root(r[0]) for r in rows[:len(y)]])
    assert len(y) == 4000 and len(rows) == 4511
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    tr, va = next(split.split(groups, y, groups))
    assert not set(groups[tr]) & set(groups[va])
    val = set(va)
    with (OUT/"split.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["guid","tag","encoding","replacements","short","group","split"])
        for i, row in enumerate(rows):
            w.writerow(row+[root(row[0]), "test" if i>=len(y) else "val" if i in val else "train"])
    counts = {}
    for g, label in zip(groups,y):
        counts.setdefault(g,set()).add(label)
    audit = dict(encoding=enc, train=Counter(y[tr]), val=Counter(y[va]), test=len(rows)-len(y),
                 train_unique_text_image=list(map(len,train_keys)), shared_text_image=list(map(len,collisions)),
                 groups=len(counts), conflicting_groups=sum(len(v)>1 for v in counts.values()))
    print(audit)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
