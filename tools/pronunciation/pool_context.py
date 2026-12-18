"""Train a word-independent grammatical role classifier, holding out whole headwords."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from orator_compiler.homographs import EDGE, WORD, features, key
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold


def context(before, after):
    f = features(before, after)
    for side, words in enumerate(
        (
            WORD.findall(EDGE.split(before)[-1].lower())[::-1],
            WORD.findall(EDGE.split(after, 1)[0].lower()),
        )
    ):
        if words:
            token = words[0]
            if len(token) >= 3:
                f.add(key(30 + side, token[-1:]))
            if len(token) >= 5:
                f.add(key(32 + side, token[-3:]))
    return f


def samples(folder):
    senses = defaultdict(dict)
    for r in csv.DictReader((folder / "wordids.tsv").open(), delimiter="\t"):
        if r["label"] in ("verb", "noun", "adjective", "adjective-noun", "résumé"):
            senses[r["homograph"]][r["wordid"]] = int(r["label"] == "verb")
    for word, labels in sorted(senses.items()):
        if len(labels) != 2 or len(set(labels.values())) != 2:
            continue
        path = folder / "train" / (word + ".tsv")
        if not path.exists():
            continue
        for r in csv.DictReader(path.open(), delimiter="\t"):
            b = r["sentence"].encode()
            a, z = int(r["start"]), int(r["end"])
            if r["wordid"] not in labels or b[a:z].lower() != word.encode():
                continue
            yield word, labels[r["wordid"]], context(b[:a].decode(), b[z:].decode())


def prompts():
    # Shared command and noun-phrase shapes. No target spellings.
    for lead in ("", "Please ", "Now ", "Then ", "Click ", "Tap ", "Select "):
        for obj in (
            "access",
            "button",
            "command",
            "playback",
            "audio",
            "video",
            "files",
            "settings",
            "a copy",
            "the selection",
            "this page",
            "all",
            "them",
            "your work",
            "tab",
            "window",
            "menu",
            "document",
            "meeting",
            "headphones",
            "search",
            "screen",
            "file",
            "call",
            "tracks",
            "speech",
            "downloads",
            "dialog",
            "slides",
            "access",
            "video",
            "recording",
            "current",
            "default",
            "session",
            "playback",
            "notifications",
            "project",
            "photos",
            "contacts",
            "folder",
            "camera",
            "microphone",
        ):
            yield lead, " " + obj, 1
    for noun in (
        "children",
        "people",
        "workers",
        "users",
        "adults",
        "students",
        "teams",
        "friends",
        "drivers",
        "neighbors",
        "birds",
        "plants",
        "couples",
        "twins",
        "dancers",
        "adults",
        "sisters",
        "cats",
        "dogs",
    ):
        for lead in ("The ", "Our ", "Many "):
            for rest in (
                " here",
                " together",
                " nearby",
                " in a city",
                " outside",
                " at home",
                " alone",
                " there",
                " on campus",
                " abroad",
                " safely",
                " upstairs",
                " in town",
                " together",
                " in the city",
            ):
                yield lead + noun, rest, 1
    for modifier in (
        "pending",
        "system",
        "automatic",
        "available",
        "software",
        "new",
        "last",
        "latest",
        "recent",
        "previous",
        "first",
        "next",
        "second",
        "old",
        "missing",
        "final",
        "selected",
        "current",
        "single",
    ):
        for article in ("The ", "Your ", "A ", "Our "):
            for rest in (
                "",
                " was useful",
                " is available",
                " failed",
                " has arrived",
                " worked",
            ):
                yield article + modifier, rest, 0
    for lead in (
        "It is",
        "It was",
        "They are",
        "We are",
        "They were",
        "It may be",
        "It went",
        "Go",
        "Now",
        "Watch",
        "They performed",
    ):
        for rest in (" now", "", " on the air", " tonight", " again", " today"):
            yield lead, rest, 0


def train(folder, path):
    rows = list(samples(folder))
    counts = Counter(k for _, _, f in rows for k in f)
    counts.update(k for l, r, _ in prompts() for k in context(l + " " if l else "", r))
    vocab = sorted(k for k, n in counts.items() if n >= 5)
    index = {k: i for i, k in enumerate(vocab)}
    a, b = zip(
        *[
            (j, index[k])
            for j, (_, _, f) in enumerate(rows)
            for k in sorted(f)
            if k in index
        ]
    )
    x = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(rows), len(vocab)))
    y = np.array([r[1] for r in rows])
    groups = [r[0] for r in rows]
    print(
        "Training examples, headwords, positives, features",
        len(y),
        len(set(groups)),
        y.sum(),
        len(vocab),
    )

    def fit(ix, C):
        clf = LogisticRegression(
            solver="liblinear", class_weight="balanced", C=C, random_state=0
        )
        aug = list(prompts())
        i, j = zip(
            *[
                (n, index[k])
                for n, (left, right, _) in enumerate(aug)
                for k in context(left + " " if left else "", right)
                if k in index
            ]
        )
        from scipy.sparse import vstack

        extra = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(aug), len(vocab)))
        clf.fit(vstack([x[ix], extra]), np.r_[y[ix], [v for _, _, v in aug]])
        return np.rint(clf.coef_[0] * 256).astype(int), round(clf.intercept_[0] * 256)

    candidates = []
    for C in [0.04, 0.2, 1]:
        outputs = {n: np.zeros(len(rows)) for n in [256, 512, 1024, 2048]}
        for tr, dev in GroupKFold(7).split(x, y, groups):
            w, bias = fit(tr, C)
            order = np.argsort(-abs(w), kind="stable")
            for n, p in outputs.items():
                keep = order[:n]
                p[dev] = x[dev][:, keep] @ w[keep] + bias
        for n, p in outputs.items():
            score = balanced_accuracy_score(y, p > 0)
            print(C, n, round(score, 5))
            candidates.append((score - n * 0.000003, C, n))
    _, C, n = max(candidates)
    w, bias = fit(np.arange(len(y)), C)
    keep = sorted(np.argsort(-abs(w), kind="stable")[:n])
    print("selected", C, n, bias)
    path.write_text(
        "// Generated by pool_context.py from WikipediaHomographData (Apache-2.0).\n"
        + f"pub const bias: i32 = {bias};\n"
        + "pub const keys = [_]u32{"
        + ",".join(str(vocab[j]) for j in keep)
        + "};\n"
        + "pub const weights = [_]i16{"
        + ",".join(str(w[j]) for j in keep)
        + "};\n"
    )


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))
