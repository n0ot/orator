"""Fit compact contextual pronunciations from WikipediaHomographData."""

import argparse
import csv
from pathlib import Path
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .phonemes import KOKORO_IPA_TO_ARPA, VOWELS


# WORDID-to-ARPAbet mappings. Some benchmark IPA contains annotation
# artifacts and American vowel variants. Keep the runtime transcriptions
# explicit and compatible with its existing phoneme inventory.
PAIRS = {
    "abuse": (("abuse_nou", "AH0 B Y UW1 S"), ("abuse_vrb", "AH0 B Y UW1 Z")),
    "bass": (("bass", "B EY1 S"), ("bass_corp", "B AE1 S")),
    "close": (("close_adj-nou", "K L OW1 S"), ("close_vrb", "K L OW1 Z")),
    "conduct": (("conduct_nou", "K AA1 N D AH0 K T"), ("conduct_vrb", "K AH0 N D AH1 K T")),
    "decrease": (("decrease_nou", "D IY1 K R IY2 S"), ("decrease_vrb", "D IH0 K R IY1 S")),
    "duplicate": (("duplicate_adj-nou", "D UW1 P L AH0 K AH0 T"), ("duplicate_vrb", "D UW1 P L AH0 K EY2 T")),
    "estimate": (("estimate_nou", "EH1 S T AH0 M AH0 T"), ("estimate_vrb", "EH1 S T AH0 M EY2 T")),
    "increase": (("increase_nou", "IH1 N K R IY2 S"), ("increase_vrb", "IH0 N K R IY1 S")),
    "insert": (("insert_nou", "IH1 N S ER2 T"), ("insert_vrb", "IH0 N S ER1 T")),
    "invalid": (("invalid_adj", "IH0 N V AE1 L AH0 D"), ("invalid_nou", "IH1 N V AH0 L AH0 D")),
    "lead": (("lead_nou-vrb", "L IY1 D"), ("lead_nou", "L EH1 D")),
    "live": (("live_vrb", "L IH1 V"), ("live_adj", "L AY1 V")),
    "minute": (("minute", "M IH1 N AH0 T"), ("minute_adj", "M AY0 N UW1 T")),
    "perfect": (("perfect_adj", "P ER1 F AH0 K T"), ("perfect_vrb", "P ER0 F EH1 K T")),
    "permit": (("permit_nou", "P ER1 M IH2 T"), ("permit_vrb", "P ER0 M IH1 T")),
    "present": (("present_adj-nou", "P R EH1 Z AH0 N T"), ("present_vrb", "P R IH0 Z EH1 N T")),
    "produce": (("produce_vrb", "P R AH0 D UW1 S"), ("produce_nou", "P R OW1 D UW2 S")),
    "progress": (("progress_nou", "P R AA1 G R EH2 S"), ("progress_vrb", "P R AH0 G R EH1 S")),
    "protest": (("protest_nou", "P R OW1 T EH2 S T"), ("protest_vrb", "P R AH0 T EH1 S T")),
    "read": (("read_present", "R IY1 D"), ("read_past", "R EH1 D")),
    "record": (("record_nou", "R EH1 K ER0 D"), ("record_vrb", "R IH0 K AO1 R D")),
    "refuse": (("refuse_vrb", "R IH0 F Y UW1 Z"), ("refuse_nou", "R EH1 F Y UW2 S")),
    "resume": (("resume_vrb", "R IH0 Z UW1 M"), ("resume_nou", "R EH1 Z AH0 M EY2")),
    "separate": (("separate_adj", "S EH1 P ER0 AH0 T"), ("separate_vrb", "S EH1 P ER0 EY2 T")),
    "suspect": (("suspect_adj-nou", "S AH1 S P EH2 K T"), ("suspect_vrb", "S AH0 S P EH1 K T")),
    "tear": (("tear_vrb", "T EH1 R"), ("tear_nou", "T IH1 R")),
    "use": (("use_nou", "Y UW1 S"), ("use_vrb", "Y UW1 Z")),
    "uses": (("uses_vrb", "Y UW1 Z AH0 Z"), ("uses_nou", "Y UW1 S AH0 Z")),
    "wind": (("wind_nou", "W IH1 N D"), ("wind_vrb", "W AY1 N D")),
    "wound": (("wound_nou-vrb", "W UW1 N D"), ("wound_vrb", "W AW1 N D")),
}
GROUPS = (
    "a an the this that these those each every another any some no",
    "i you he she it we they",
    "my your his her its our their",
    "am is are was were be been being",
    "do does did don't doesn't didn't",
    "has have had hasn't haven't hadn't i've we've they've you've",
    "will would can could may might must shall should won't wouldn't can't couldn't",
    "to of for at by on in into from with over through under between near",
    "today tonight tomorrow daily annually usually often always every",
    "last yesterday previously earlier recently ago",
    "and or but if when while though because although",
    "already just never not ever still yet only",
    "fish fishing fisherman fishermen trout salmon perch striped sea lake caught catch bait hook swam swim fishing boat aquatic",
    "music musical musician guitar guitars drums band amplifier speaker sound solo note notes concert bassist player keyboard strings radio",
    "metal metallic material materials paint pipes pipe shot foil bullet bullets solder poison poisoning toxic alloy zinc copper steel weights",
    "weather storm strong gust gusts blowing blew branch air cold gale breeze sails",
)
# Retain existing fallbacks where encyclopedic context transfers poorly to
# everyday reading. These pairs still get the shared grammatical cues.
SYNTAX_ONLY = {"live", "permit"}
CATEGORY = {token: i for i, group in reversed(list(enumerate(GROUPS))) for token in group.split()}
DOMAIN_CLASSES = {name: CATEGORY[token] for name, token in (
    ("fishing", "fisherman"), ("music", "guitar"), ("materials", "alloy"), ("weather", "gale"),
)}
EDGE = re.compile(r"[^a-zA-Z0-9' \t]")
WORD = re.compile(r"[a-z0-9']+")
IPA_GROUPS = {
    "aɪ": "I", "aʊ": "W", "eɪ": "A", "oʊ": "O", "ɔɪ": "Y",
    "tʃ": "ʧ", "dʒ": "ʤ", "ɜɹ": "ɝ", "əɹ": "ɚ",
}


def benchmark_pronunciation(ipa):
    """Read the benchmark's IPA, rejecting unfamiliar symbols."""
    for original, replacement in IPA_GROUPS.items():
        ipa = ipa.replace(original, replacement)
    phones = []
    stress = 0
    for symbol in ipa:
        if symbol in "'ˈˌ":
            stress = 2 if symbol == "ˌ" else 1
        elif symbol != "ː":
            phone = KOKORO_IPA_TO_ARPA.get(symbol)
            if phone is None or phone in {"SP", "SIL"}:
                return None
            if phone in VOWELS:
                phone += str(stress)
                stress = 0
            phones.append(phone)
    return " ".join(phones) if not stress else None


def dictionary_pairs(dataset):
    """Join labeled senses to exact, distinct CMUdict readings."""
    import cmudict

    dictionary = cmudict.dict()
    labels = {}
    with (dataset / "wordids.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            labels.setdefault(row["homograph"], []).append(row)

    for word, senses in sorted(labels.items()):
        if word in PAIRS or not word.islower() or not word.isascii() or not word.isalpha() or len(senses) != 2:
            continue
        readings = {" ".join(pron) for pron in dictionary.get(word, [])}
        pair = tuple((row["wordid"], benchmark_pronunciation(row["pronunciation"])) for row in senses)
        pronunciations = {pron for _, pron in pair}
        if len(pronunciations) == 2 and pronunciations <= readings:
            yield word, pair


def key(slot, value):
    h = 2166136261 ^ slot
    for char in value.encode("ascii"):
        h = ((h ^ char) * 16777619) & 0xFFFFFFFF
    return h


def features(before, after):
    left = WORD.findall(EDGE.split(before)[-1].lower())[::-1]
    right = WORD.findall(EDGE.split(after, maxsplit=1)[0].lower())
    output = set()
    for side, words in enumerate((left, right)):
        for i, word in enumerate(words[:5]):
            slot = 1 + side * 12 + min(i, 2)
            output.add(key(slot, word))
            output.add(key(7 + side * 12, word))
            if word in CATEGORY:
                output.add(key(slot + 4, str(CATEGORY[word])))
                output.add(key(11 + side * 12, str(CATEGORY[word])))
            if len(word) >= 4:
                output.add(key(8 + side * 12 + min(i, 2), word[-2:]))
        if not words:
            output.add(key(1 + side * 12, ""))
    return output


def samples(directory, word, pair):
    labels = {label: i for i, (label, _) in enumerate(pair)}
    with (directory / f"{word}.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            text = row["sentence"].encode()
            lo, hi = int(row["start"]), int(row["end"])
            if row["wordid"] in labels and text[lo:hi].lower() == word.encode():
                before, after = text[:lo].decode(), text[hi:].decode()
                yield features(before, after), labels[row["wordid"]]


def fit(rows):
    counts = {}
    for keys, _ in rows:
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
    vocab = sorted(k for k, n in counts.items() if n >= 3)
    index = {key: i for i, key in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)))
    for i, (keys, _) in enumerate(rows):
        x[i, [index[k] for k in keys if k in index]] = 1
    clf = LogisticRegression(C=1.5, solver="liblinear", class_weight="balanced", random_state=0)
    clf.fit(x, [label for _, label in rows])
    weights = np.rint(clf.coef_[0] * 1024).astype(int)
    return int(round(clf.intercept_[0] * 1024)), {k: int(w) for k, w in zip(vocab, weights, strict=True) if abs(w) >= 50}


def predictions(bias, weights, rows, fallback=None):
    for keys, _ in rows:
        score = bias + sum(weights.get(k, 0) for k in keys)
        yield fallback if fallback is not None and abs(score) < 480 else int(score > 0)


def train_score(rows, fallback):
    labels = [label for _, label in rows]
    totals = np.bincount(labels, minlength=2)
    if min(totals) < 12:
        return None
    correct = np.zeros(2)
    for learn, test in StratifiedKFold(5, shuffle=True, random_state=0).split(labels, labels):
        bias, weights = fit([rows[i] for i in learn])
        held = [rows[i] for i in test]
        for guess, (_, expected) in zip(predictions(bias, weights, held, fallback), held, strict=True):
            correct[expected] += guess == expected
    return correct / totals, int(sum(correct) - totals[fallback])


def train(dataset, output, expand=False):
    models, scores = {}, {}
    pairs = dict(PAIRS)
    expansion = dict(dictionary_pairs(dataset)) if expand else {}
    pairs.update(expansion)
    if expansion:
        import cmudict

        dictionary = cmudict.dict()
    for word, pair in sorted(pairs.items()):
        train_rows = list(samples(dataset / "train", word, pair))
        eval_rows = list(samples(dataset / "eval", word, pair))
        fallback = None
        if word in expansion:
            first = " ".join(dictionary[word][0])
            fallback = next((i for i, (_, pron) in enumerate(pair) if pron == first), None)
            if fallback is None:
                continue
            gate = train_score(train_rows, fallback)
            if gate is None or min(gate[0]) < 0.60 or gate[1] <= 0:
                continue
        bias, weights = fit(train_rows)
        preds = predictions(bias, weights, eval_rows, fallback)
        if word in SYNTAX_ONLY:
            weights = {}
        models[word] = (pair, bias, weights)
        scores[word] = {"train": len(train_rows), "eval": len(eval_rows), "weights": len(weights),
                        "model_correct": sum(p == y for p, (_, y) in zip(preds, eval_rows, strict=True))}
        if fallback is not None:
            scores[word]["dictionary_correct"] = sum(y == fallback for _, y in eval_rows)
            scores[word]["train_cv_by_reading"] = gate[0].tolist()
    out = [
        "// Generated by compiler/orator_compiler/homographs.py.",
        "// Training data: WikipediaHomographData (Apache-2.0).",
        'pub const Weight = struct { feature: u16, value: i16 };',
        'pub const Model = struct { word: []const u8, pron: [2][]const u8, verb: ?u1, bias: i16, start: u16, end: u16 };',
    ]
    out.extend(f"pub const {name}: u8 = {value};" for name, value in DOMAIN_CLASSES.items())
    out.append('pub const classes = [_]struct { word: []const u8, class: u8 }{')
    for word, category in sorted(CATEGORY.items()):
        out.append(f'    .{{ .word = "{word}", .class = {category} }},')
    out.extend(("};", "pub const feature_keys = [_]u32{"))
    # Keep the full feature hashes once. Each model's contiguous weight range
    # stays sorted by hash for binary search in the runtime.
    feature_keys = sorted({key for _, _, weights in models.values() for key in weights})
    indices = {key: i for i, key in enumerate(feature_keys)}
    out.extend(f"    0x{key:08x}," for key in feature_keys)
    out.extend(("};", "pub const models = [_]Model{"))
    entries = []
    for word, (pair, bias, weights) in models.items():
        p0, p1 = [pron for _, pron in pair]
        verbs = [i for i, (label, _) in enumerate(pair) if label.endswith("_vrb") or label.endswith("-vrb")]
        verb = str(verbs[0]) if word not in expansion and len(verbs) == 1 else "null"
        start = len(entries)
        entries.extend((indices[key], value) for key, value in sorted(weights.items()))
        out.append(f'    .{{ .word = "{word}", .pron = .{{ "{p0}", "{p1}" }}, .verb = {verb}, '
                   f'.bias = {bias}, .start = {start}, .end = {len(entries)} }},')
    out.extend(("};", "pub const weights = [_]Weight{"))
    out.extend(f"    .{{ .feature = {feature}, .value = {value} }}," for feature, value in entries)
    out.append("};")
    output.write_text("\n".join(out) + "\n")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to the dataset's data directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--expand", action="store_true", help="Learn additional pairs with exact CMUdict readings")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output, args.expand), indent=2))
