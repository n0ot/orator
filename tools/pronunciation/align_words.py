import hashlib
import json
import math
import multiprocessing as mp
import re
from collections import Counter, defaultdict
from pathlib import Path

import cmudict
import numpy as np
from orator_compiler.lts_train import _aligned_chunks

base = Path(__file__).parent


def split(w):
    key = re.sub(r"(ing|edly|ed|ly|es|s)$", "", w)[:5]
    return min(
        2, int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little") % 20
    )  # 0 test 1 dev 2 training


def assign(row):
    w, raw = row
    phones = tuple(p.rstrip("012") for p in raw)
    chunks = _aligned_chunks(w, phones, costs)
    i = 0
    result = []
    for chunk in chunks:
        result.append(" ".join(raw[i : i + len(chunk)]))
        i += len(chunk)
    return result


if __name__ == "__main__":
    words = {
        w: ps
        for w, ps in cmudict.dict().items()
        if re.fullmatch("[a-z]{2,25}", w) and len(ps[0]) <= 2 * len(w)
    }
    tr = [(w, ps[0]) for w, ps in words.items() if split(w) == 2]
    counts = defaultdict(Counter)
    for w, raw in tr:
        if len(w) == len(raw):
            for l, p in zip(w, raw):
                counts[l][(p.rstrip("012"),)] += 1
    for l in "abcdefghijklmnopqrstuvwxyz":
        counts[l][()] += 4
    for i in range(5):
        costs = {
            l: {k: -math.log(v / c.total()) for k, v in c.items()}
            for l, c in counts.items()
        }
        with mp.get_context("fork").Pool(9) as pool:
            ys = pool.map(assign, tr, chunksize=500)
        counts = defaultdict(Counter)
        for (w, _), y in zip(tr, ys):
            for l, c in zip(w, y):
                counts[l][tuple(re.sub("[012]", "", c).split())] += 1
        print(i, len(tr), sum(map(len, counts.values())))
        if i == 4:
            break
    freq = Counter(c for y in ys for c in y)
    classes = sorted(c for c, n in freq.items() if n >= 40)
    idx = {c: i for i, c in enumerate(classes)}

    def context(w):
        a = [0] * 6 + [ord(c) - 96 for c in w] + [0] * 6
        return [a[i : i + 13] for i in range(len(w))]

    rows = [
        x + [idx[c]]
        for (w, _), y in zip(tr, ys)
        for x, c in zip(context(w), y)
        if c in idx
    ]
    np.save(base / "align.npy", np.array(rows, dtype="u1"))
    for i in [0, 1]:
        z = {w: v for w, v in words.items() if split(w) == i}
        np.save(
            base / f"eval{i}.npy",
            np.array([x for w in z for x in context(w)], dtype="u1"),
        )
        (base / f"eval{i}.json").write_text(json.dumps(z))
    (base / "chunks.json").write_text(json.dumps(classes))
    print(len(rows), len(classes))
