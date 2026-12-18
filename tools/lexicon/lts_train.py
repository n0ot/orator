"""Train deterministic CART Letter-to-Sound (LTS) decision trees + build gold English dictionary."""

from __future__ import annotations

import math
import random
import struct
from collections import Counter, defaultdict
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .phonemes import PHONEME_TO_ID, VOWELS

EMPTY_NODE = 0xFFFF_FFFF

# Modern technical, screen-reader, and everyday words missing from 1990s CMUdict
EXTRA_LEXICON: dict[str, str] = {
    "zig": "Z IH1 G",
    "orator": "AO1 R AH0 T ER0",
    "lector": "L EH1 K T ER0",
    "kokoro": "K OW1 K OW0 R OW0",
    "github": "G IH1 T HH AH2 B",
    "json": "JH EY1 S AA0 N",
    "yaml": "Y AE1 M AH0 L",
    "toml": "T AA1 M AH0 L",
    "linux": "L IH1 N AH0 K S",
    "macos": "M AE1 K OW2 EH1 S",
    "sqlite": "EH1 S K Y UW2 EH1 L L AY1 T",
    "regex": "R EH1 JH EH2 K S",
    "async": "EY1 S IH2 NG K",
    "struct": "S T R AH1 K T",
    "enum": "IY1 N AH0 M",
    "ffmpeg": "EH1 F EH1 F EH1 M P EH2 G",
    "unicode": "Y UW1 N AH0 K OW2 D",
    "emoji": "IH0 M OW1 JH IY0",
    "oauth": "OW1 AO2 TH",
    "docker": "D AA1 K ER0",
    "wifi": "W AY1 F AY2",
    "podcast": "P AA1 D K AE2 S T",
    "checkbox": "CH EH1 K B AA2 K S",
    "keystroke": "K IY1 S T R OW2 K",
    "megabytes": "M EH1 G AH0 B AY2 T S",
    "milliseconds": "M IH1 L AH0 S EH2 K AH0 N D Z",
    "synthesizer": "S IH1 N TH AH0 S AY2 Z ER0",
    "deterministic": "D IH0 T ER2 M AH0 N IH1 S T IH0 K",
    "refactor": "R IY0 F AE1 K T ER0",
    "refactoring": "R IY0 F AE1 K T ER0 IH0 NG",
    "unread": "AH2 N R EH1 D",
    "unclickable": "AH0 N K L IH1 K AH0 B AH0 L",
    "formant": "F AO1 R M AH0 N T",
    "formants": "F AO1 R M AH0 N T S",
    "phoneme": "F OW1 N IY2 M",
    "phonemes": "F OW1 N IY2 M Z",
    "diphone": "D AY1 F OW2 N",
    "diphones": "D AY1 F OW2 N Z",
    "prosody": "P R AA1 S AH0 D IY0",
    "barge": "B AA1 R JH",
    "voicing": "V OY1 S IH0 NG",
    "fricative": "F R IH1 K AH0 T IH0 V",
    "plosive": "P L OW1 S IH0 V",
    "hotfix": "HH AA1 T F IH2 K S",
    "livestream": "L AY1 V S T R IY2 M",
    "touchscreen": "T AH1 CH S K R IY2 N",
    "screenreader": "S K R IY1 N R IY2 D ER0",
    # Select the intended LOT and THOUGHT vowels for the unmerged reader.
    "caught": "K AO1 T",
    "bought": "B AO1 T",
    "bot": "B AA1 T",
    "bots": "B AA1 T S",
}


def _encode_char(c: str) -> int:
    if "a" <= c <= "z":
        return ord(c) - ord("a") + 1
    if c == "'":
        return 27
    return 0


def build_gold_dict_blob() -> bytes:
    """Merge CMUdict + EXTRA_LEXICON into the sorted binary format for src/g2p.zig."""
    import cmudict

    merged: dict[str, str] = {}
    for word, prons in cmudict.dict().items():
        if not prons:
            continue
        w = word.lower().strip()
        if not w or not all(ch.isascii() and (ch.isalpha() or ch == "'") for ch in w):
            continue
        merged[w] = " ".join(prons[0])

    # Modern lexicon overrides/extends CMUdict
    for w, p in EXTRA_LEXICON.items():
        merged[w.lower()] = p

    entries = sorted(merged.items(), key=lambda kv: kv[0].encode("ascii"))
    offsets: list[int] = []
    payload = bytearray()
    for w, p in entries:
        offsets.append(len(payload))
        payload.extend(f"{w}\t{p}\n".encode("ascii"))

    header = bytearray()
    header.extend(struct.pack("<I", len(entries)))
    for off in offsets:
        header.extend(struct.pack("<I", off))
    return bytes(header) + bytes(payload)


def _aligned_chunks(word, phones, costs):
    """Find the least-cost monotone assignment of zero to two phones per letter."""
    count = len(phones)
    previous = [0.0] + [math.inf] * count
    steps = []
    for i, letter in enumerate(word):
        current = [math.inf] * (count + 1)
        sizes = [0] * (count + 1)
        # Leave enough phones for the remaining letters to consume.
        for end in range(max(0, count - 2 * (len(word) - i - 1)), min(count, 2 * (i + 1)) + 1):
            for size in range(min(2, end) + 1):
                chunk = phones[end-size:end]
                penalty = costs[letter].get(chunk, 12.0 if size < 2 else 16.0)
                value = previous[end-size] + penalty
                if value < current[end]:
                    current[end], sizes[end] = value, size
        steps.append(sizes)
        previous = current
    chunks = []
    end = count
    for sizes in reversed(steps):
        size = sizes[end]
        chunks.append(phones[end-size:end])
        end -= size
    return chunks[::-1]


def train_cart_lts(max_depth: int = 9, max_words: int = 35000) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    """Train the per-letter CART trees on aligned CMUdict pronunciations."""
    import cmudict

    per_letter_X: dict[int, list[list[int]]] = defaultdict(list)
    per_letter_y: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    per_letter_stress = defaultdict(list)
    pronunciations = cmudict.dict()
    words = []
    for word, prons in pronunciations.items():
        if not prons or not word.isascii() or not word.isalpha() or not 2 <= len(word) <= 14:
            continue
        phones = tuple(p.rstrip("012") for p in prons[0])
        if 0 < len(phones) <= 2 * len(word) and all(p in PHONEME_TO_ID for p in phones):
            words.append((word, phones))
    random.Random(42).shuffle(words)
    words = words[:max_words]

    # Equal-length examples anchor the first alignment. Re-estimating the
    # chunk counts then captures silent letters, digraphs and sounds like /ks/.
    counts = defaultdict(Counter)
    for word, phones in words:
        if len(word) == len(phones):
            for letter, phone in zip(word, phones):
                counts[letter][(phone,)] += 1
    for letter in "abcdefghijklmnopqrstuvwxyz":
        counts[letter][()] += 4
    for iteration in range(3):
        costs = {}
        for letter, histogram in counts.items():
            total = sum(histogram.values())
            costs[letter] = {chunk: -math.log(n / total) for chunk, n in histogram.items()}
        if iteration == 2:
            break
        counts = defaultdict(Counter)
        for word, phones in words:
            for letter, chunk in zip(word, _aligned_chunks(word, phones, costs)):
                counts[letter][chunk] += 1

    for word, phones in words:
        cursor = 0
        for i, chunk in enumerate(_aligned_chunks(word, phones, costs)):
            li = ord(word[i]) - ord("a")
            per_letter_X[li].append([
                _encode_char(word[i + off]) if 0 <= i + off < len(word) else 0
                for off in (-3, -2, -1, 1, 2, 3)
            ])
            per_letter_y[li].append(chunk)
            accented = pronunciations[word][0][cursor:cursor + len(chunk)]
            per_letter_stress[li].append([p.endswith("1") for p in accented])
            cursor += len(chunk)

    ordered = sorted({chunk for chunks in per_letter_y.values() for chunk in chunks})
    ranks = {chunk: i for i, chunk in enumerate(ordered)}
    roots = [EMPTY_NODE] * 26
    nodes: list[tuple[int, int, int, int]] = []

    for li in range(26):
        Xs = per_letter_X.get(li)
        ys = per_letter_y.get(li)
        if not Xs:
            continue

        X = np.array(Xs, dtype=np.int16)
        y = np.array([ranks[chunk] for chunk in ys], dtype=np.int32)
        clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=8, random_state=42)
        clf.fit(X, y)
        t = clf.tree_

        # Estimate primary stress for each emitted vowel using examples whose
        # aligned phones agree with the leaf's prediction.
        stress_counts = np.zeros((t.node_count, 2), dtype=np.int32)
        matches = np.zeros(t.node_count, dtype=np.int32)
        predicted = clf.classes_[t.value[:, 0].argmax(axis=1)]
        for leaf, label, accents in zip(clf.apply(X), y, per_letter_stress[li]):
            if predicted[leaf] == label:
                matches[leaf] += 1
                for slot, accent in enumerate(accents):
                    stress_counts[leaf, slot] += accent

        base_idx = len(nodes)
        roots[li] = base_idx
        sk_count = int(t.node_count)
        nodes.extend([(0, 0, 0, 0)] * sk_count)

        for sk_i in range(sk_count):
            lc = int(t.children_left[sk_i])
            rc = int(t.children_right[sk_i])
            if lc == -1 and rc == -1:
                class_idx = int(np.argmax(t.value[sk_i][0]))
                phones = [PHONEME_TO_ID[p] for p in ordered[int(clf.classes_[class_idx])]]
                first, second = (phones + [0xFFFF, 0xFFFF])[:2]
                # Zero is reserved for leaves from the original unstressed packs.
                stress = 0
                for slot, phone in enumerate(ordered[int(clf.classes_[class_idx])]):
                    if phone in VOWELS:
                        probability = (stress_counts[sk_i, slot] + 1) / (matches[sk_i] + 2)
                        stress |= (1 + round(254 * probability)) << (8 * slot)
                nodes[base_idx + sk_i] = (0, stress, first, second)
            else:
                feat = int(t.feature[sk_i]) + 1  # 1..6 matching src/ovox.zig
                thresh = max(0, int(np.floor(float(t.threshold[sk_i]))))
                nodes[base_idx + sk_i] = (feat, thresh, base_idx + lc, base_idx + rc)

    return roots, nodes
