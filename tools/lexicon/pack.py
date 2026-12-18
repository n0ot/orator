"""CART decision-tree clustering, leaf pruning, CMUdict packing, and .ovox binary writer."""

from __future__ import annotations

import struct
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .adpcm import encode_unit
from .features import ExtractedUnit
from .phonemes import PHONEMES, phoneme_class

MAGIC = b"OVOX"
VERSION = 1
EMPTY_NODE = 0xFFFF_FFFF

# Feature IDs matching src/cart.zig:
# 1=left_phone, 2=right_phone, 3=stress, 4=pos_in_word, 5=pos_in_phrase, 6=left_class, 7=right_class
FEATURE_IDS = (1, 2, 3, 4, 5, 6, 7)


def _unit_context_vec(u: ExtractedUnit) -> list[int]:
    return [
        u.left_phone,
        u.right_phone,
        u.stress,
        u.pos_in_word,
        u.pos_in_phrase,
        phoneme_class(PHONEMES[u.left_phone]),
        phoneme_class(PHONEMES[u.right_phone]),
    ]


def _unit_acoustic_vec(u: ExtractedUnit) -> np.ndarray:
    return np.concatenate(
        [
            np.array([u.mean_f0 / 200.0, u.start_energy, u.end_energy], dtype=np.float32),
            u.start_lsf[:4],
            u.end_lsf[:4],
        ]
    )


def build_cmudict_blob() -> bytes:
    """Pack CMUdict into the sorted binary format expected by src/g2p.zig lookupDict()."""
    import cmudict

    entries: list[tuple[str, str]] = []
    raw_dict = cmudict.dict()
    for word, prons in raw_dict.items():
        if not prons:
            continue
        w = word.lower().strip()
        if not w or not all(ch.isascii() and (ch.isalpha() or ch == "'") for ch in w):
            continue
        pron_str = " ".join(prons[0])
        entries.append((w, pron_str))

    entries.sort(key=lambda kv: kv[0].encode("ascii"))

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


def cluster_prune_and_pack(
    units: list[ExtractedUnit],
    out_path: Path,
    sample_rate: int = 16000,
    max_leaf_units: int = 12,
    max_tree_depth: int = 5,
    embed_dict: bool = True,
) -> dict:
    """Cluster units with CART per (phoneme_id, half), prune leaves, encode ADPCM, and write .ovox."""
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, u in enumerate(units):
        grouped[(u.phoneme_id, u.half)].append(idx)

    # First pass: train CART trees and select pruned unit indices
    cart_roots = [EMPTY_NODE] * (len(PHONEMES) * 2)
    cart_nodes_raw: list[tuple[int, int, int, int, int]] = []  # (feature_id, thresh, left/start, right/count, op)
    leaf_unit_refs: list[int] = []  # original indices into `units`, remapped after pruning
    kept_orig_set: set[int] = set()

    for pid in range(len(PHONEMES)):
        for half in (0, 1):
            slot = pid * 2 + half
            idxs = grouped.get((pid, half), [])
            if not idxs:
                continue

            if len(idxs) <= max_leaf_units:
                # Single leaf node
                start = len(leaf_unit_refs)
                leaf_unit_refs.extend(idxs)
                kept_orig_set.update(idxs)
                cart_roots[slot] = len(cart_nodes_raw)
                cart_nodes_raw.append((0, 0, start, len(idxs), 0))
                continue

            X = np.array([_unit_context_vec(units[i]) for i in idxs], dtype=np.float32)
            Y = np.array([_unit_acoustic_vec(units[i]) for i in idxs], dtype=np.float32)

            tree = DecisionTreeRegressor(
                max_depth=max_tree_depth,
                min_samples_leaf=max(3, max_leaf_units // 2),
                random_state=42,
            )
            tree.fit(X, Y)
            t = tree.tree_

            # Map each unit to its leaf
            leaf_ids = tree.apply(X)
            leaf_to_members: dict[int, list[int]] = defaultdict(list)
            for local_i, lid in enumerate(leaf_ids):
                leaf_to_members[int(lid)].append(local_i)

            # Emit sklearn tree nodes recursively
            base_node_idx = len(cart_nodes_raw)
            cart_roots[slot] = base_node_idx

            # Pre-allocate slots for all sklearn nodes
            sk_count = int(t.node_count)
            cart_nodes_raw.extend([(0, 0, 0, 0, 0)] * sk_count)

            for sk_i in range(sk_count):
                left_c = int(t.children_left[sk_i])
                right_c = int(t.children_right[sk_i])
                if left_c == -1 and right_c == -1:
                    # Leaf: prune to top `max_leaf_units` closest to acoustic centroid
                    members = leaf_to_members.get(sk_i, [])
                    if len(members) > max_leaf_units:
                        vecs = Y[members]
                        centroid = np.mean(vecs, axis=0)
                        dists = np.linalg.norm(vecs - centroid, axis=1)
                        order = np.argsort(dists)[:max_leaf_units]
                        chosen = [idxs[members[o]] for o in order]
                    else:
                        chosen = [idxs[m] for m in members]
                    start = len(leaf_unit_refs)
                    leaf_unit_refs.extend(chosen)
                    kept_orig_set.update(chosen)
                    cart_nodes_raw[base_node_idx + sk_i] = (0, 0, start, len(chosen), 0)
                else:
                    feat_col = int(t.feature[sk_i])
                    feat_id = FEATURE_IDS[feat_col]
                    thresh = max(0, int(np.floor(float(t.threshold[sk_i]))))
                    cart_nodes_raw[base_node_idx + sk_i] = (
                        feat_id,
                        thresh,
                        base_node_idx + left_c,
                        base_node_idx + right_c,
                        0,  # <= threshold
                    )

    # Remap kept units into dense array (preserving original order for cache locality!)
    kept_orig_sorted = sorted(kept_orig_set)
    orig_to_new = {orig: new for new, orig in enumerate(kept_orig_sorted)}
    leaf_units_dense = [orig_to_new[o] for o in leaf_unit_refs]

    # Encode kept units' audio (4-bit IMA-ADPCM) & pack pitchmarks + UnitRecord structs
    audio_pool = bytearray()
    pitchmarks_pool: list[int] = []
    unit_records_bytes = bytearray()

    for orig_idx in kept_orig_sorted:
        u = units[orig_idx]
        pred, step_idx, adpcm_bytes = encode_unit(u.pcm_i16)
        a_off = len(audio_pool)
        audio_pool.extend(adpcm_bytes)

        pm_off = len(pitchmarks_pool)
        u_pms = [min(65535, max(0, pm)) for pm in u.pitchmarks]
        pitchmarks_pool.extend(u_pms)

        # Pack UnitRecord (128 bytes, exact match with src/cvox.zig!)
        rec = struct.pack(
            "<IIHHHBBBBhBBHIIIHHfffff8f8ff",
            u.run_id,
            u.seq_idx,
            u.phoneme_id,
            u.left_phone,
            u.right_phone,
            u.half,
            u.stress,
            u.pos_in_word,
            u.pos_in_phrase,
            pred,
            step_idx,
            u.voiced,
            len(u.pcm_i16),
            a_off,
            len(adpcm_bytes),
            pm_off,
            len(u_pms),
            0,  # reserved
            float(u.mean_f0),
            float(u.start_f0),
            float(u.end_f0),
            float(u.start_energy),
            float(u.end_energy),
            *[float(x) for x in u.start_lsf[:8]],
            *[float(x) for x in u.end_lsf[:8]],
            0.0,  # pad
        )
        assert len(rec) == 128, f"Expected 128 bytes, got {len(rec)}"
        unit_records_bytes.extend(rec)

    # Phoneme table ([num_phonemes][8]u8)
    phoneme_bytes = bytearray()
    for name in PHONEMES:
        b = name.encode("ascii")[:8]
        phoneme_bytes.extend(b + b"\x00" * (8 - len(b)))

    cart_roots_bytes = struct.pack(f"<{len(cart_roots)}I", *cart_roots)
    cart_nodes_bytes = bytearray()
    for feat_id, thresh, l_or_s, r_or_c, op in cart_nodes_raw:
        cart_nodes_bytes.extend(struct.pack("<HHIII", feat_id, thresh, l_or_s, r_or_c, op))

    leaf_units_bytes = struct.pack(f"<{len(leaf_units_dense)}I", *leaf_units_dense)
    pm_bytes = struct.pack(f"<{len(pitchmarks_pool)}H", *pitchmarks_pool) if pitchmarks_pool else b""
    dict_blob = build_cmudict_blob() if embed_dict else b""

    # Assemble aligned sections
    buf = bytearray(96)  # Header placeholder

    def append_aligned(data: bytes) -> int:
        while len(buf) % 8 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        return off

    phoneme_off = append_aligned(bytes(phoneme_bytes))
    cart_roots_off = append_aligned(cart_roots_bytes)
    cart_nodes_off = append_aligned(bytes(cart_nodes_bytes))
    leaf_units_off = append_aligned(leaf_units_bytes)
    units_off = append_aligned(bytes(unit_records_bytes))
    pm_off = append_aligned(pm_bytes)
    audio_off = append_aligned(bytes(audio_pool))
    dict_off = append_aligned(dict_blob) if dict_blob else 0

    header = struct.pack(
        "<4sIIIIIIIIIIIIIIIIII5I",
        MAGIC,
        VERSION,
        sample_rate,
        len(PHONEMES),
        len(cart_roots),
        len(cart_nodes_raw),
        len(leaf_units_dense),
        len(kept_orig_sorted),
        len(pitchmarks_pool),
        len(audio_pool),
        phoneme_off,
        cart_roots_off,
        cart_nodes_off,
        leaf_units_off,
        units_off,
        pm_off,
        audio_off,
        dict_off,
        len(dict_blob),
        0, 0, 0, 0, 0,
    )
    assert len(header) == 96, f"Expected 96 bytes header, got {len(header)}"
    buf[0:96] = header

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)

    stats = {
        "out_path": str(out_path),
        "file_mb": round(len(buf) / (1024 * 1024), 2),
        "total_extracted_units": len(units),
        "kept_units": len(kept_orig_sorted),
        "prune_ratio": round(1.0 - len(kept_orig_sorted) / max(len(units), 1), 3),
        "cart_nodes": len(cart_nodes_raw),
        "audio_mb": round(len(audio_pool) / (1024 * 1024), 2),
        "dict_mb": round(len(dict_blob) / (1024 * 1024), 2),
    }
    return stats
