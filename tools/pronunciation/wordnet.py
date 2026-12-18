import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
from torch import nn

root = Path(__file__).parent
t.set_num_threads(1)
classes = json.loads((root / "chunks.json").read_text())


class Spell(nn.Module):
    def __init__(self, r, h):
        super().__init__()
        self.r = r
        self.emb = nn.Embedding(27, 12)
        self.net = nn.Sequential(
            nn.Linear(12 * (2 * r + 1), h),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(h, len(classes)),
        )

    def forward(self, x):
        return self.net(self.emb(x[:, 6 - self.r : 7 + self.r]).flatten(1))


def evaluate(net, which):
    words = json.loads((root / f"eval{which}.json").read_text())
    x = t.tensor(np.load(root / f"eval{which}.npy"), dtype=t.long)
    with t.no_grad():
        idx = t.cat([net(z).argmax(1) for z in x.split(4096)]).tolist()
    out = {}
    a = b = k = 0
    for w, refs in words.items():
        seq = " ".join(classes[j] for j in idx[k : k + len(w)] if classes[j])
        k += len(w)
        out[w] = seq
        a += seq.split() in refs
        b += any(
            re.sub("[012]", "", seq) == re.sub("[012]", "", " ".join(ref))
            for ref in refs
        )
    return a / len(words), b / len(words), out


def train(i):
    t.manual_seed(932 + i)
    r = [4, 5, 6][i % 3]
    h = [64, 96, 128][i // 3]
    m = Spell(r, h)
    opt = t.optim.AdamW(m.parameters(), lr=0.004)
    x = t.tensor(np.load(root / "align.npy"), dtype=t.long)
    best = 0
    start = time.time()
    for epoch in range(26):
        if epoch in [14, 21, 24]:
            opt.param_groups[0]["lr"] *= 0.35
        m.train()
        for ix in t.randperm(len(x)).split(1536):
            z = x[ix]
            logits = m(z)
            loss = nn.functional.cross_entropy(logits, z[:, -1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % 2 == 1:
            m.eval()
            a, b, _ = evaluate(m, 1)
            score = a + b
            print(epoch, round(a, 4), round(b, 4), round(time.time() - start, 1))
            if score > best:
                best = score
                t.save((r, h, m.state_dict(), a, b), root / f"{i}.tmp")
                os.replace(root / f"{i}.tmp", root / f"{i}.pt")


if __name__ == "__main__":
    train(int(sys.argv[1]))
