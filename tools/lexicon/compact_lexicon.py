"""Build a Klatt pack whose lexicon stores exceptions to native pronunciation rules."""

import argparse
from collections import defaultdict
import ctypes as C
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from .formant_table import HEADER, MAGIC
from .front_dictionary import _front_code, _indexed_entries, _restore_index
from .klatt_profile import PROFILE_VERSION, SETTINGS, TUNING
from .lts_train import EXTRA_LEXICON

COMPOUND_TABLE = Path(__file__).resolve().parents[2] / "src/compound_data.zig"
COMPOUND_ENTRY = re.compile(rb"([a-z]+)\\x[0-9a-f]{2}")


class Frontend:
    """Query the same text frontend used by the indexed screen-reader stream."""

    def __init__(self, path):
        self.lib = C.CDLL(str(path.resolve()))
        for name, args, result in (
            ("orator_open_file", (C.c_char_p, C.POINTER(C.c_void_p)), C.c_int),
            ("orator_close", (C.c_void_p,), None),
            ("orator_text_to_phonemes", (C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p),
                                        C.POINTER(C.c_size_t)), C.c_int),
            ("orator_free_phonemes", (C.c_void_p,), None),
        ):
            function = getattr(self.lib, name)
            function.argtypes = args
            function.restype = result

    def open(self, path):
        handle = C.c_void_p()
        if self.lib.orator_open_file(bytes(path), C.byref(handle)) != 0:
            raise ValueError(f"Could not open {path}")
        return handle

    def phones(self, voice, text):
        out = C.c_void_p()
        count = C.c_size_t()
        if self.lib.orator_text_to_phonemes(voice, text, C.byref(out), C.byref(count)) != 0:
            raise ValueError(f"Could not pronounce {text!r}")
        try:
            # orator_phoneme_t consists of nine name bytes and four u8 fields.
            return C.string_at(out, count.value * 13) if count.value else b""
        finally:
            if out:
                self.lib.orator_free_phonemes(out)


class Lexicon:
    def __init__(self, raw):
        if len(raw) < HEADER.size:
            raise ValueError("Truncated OVOX header")
        self.header = list(HEADER.unpack_from(raw))
        magic, version, rate, count = self.header[:4]
        offset, length, profile_offset, profile_size = self.header[-4:]
        end = offset + length
        if (magic != MAGIC or version not in (8, PROFILE_VERSION) or rate != 48000
                or not HEADER.size <= offset < end <= len(raw)):
            raise ValueError("Expected a 48 kHz Klatt OVOX v8 or v9 voice")
        if version == 8:
            if end != len(raw) or profile_offset or profile_size:
                raise ValueError("Expected a trailing v8 dictionary")
        elif (profile_offset != ((end + 7) & ~7) or profile_offset + profile_size != len(raw)
              or profile_size != SETTINGS.size + count * TUNING.size):
            raise ValueError("Invalid v9 tuning section")
        self.prefix = raw[HEADER.size:offset]
        self.profile = raw[profile_offset:] if profile_offset else b""
        index = _restore_index(raw[offset:end], coded_headers=True, paired_phones=True)
        self.entries = dict(_indexed_entries(bytes(index)))
        self.dictionary_size = length

    def pack(self, keys):
        ordered = sorted(keys)
        index = bytearray(struct.pack("<I", len(ordered)))
        records = bytearray()
        for word in ordered:
            index.extend(struct.pack("<I", len(records)))
            records.extend(word + b"\t" + self.entries[word] + b"\n")
        index.extend(records)
        dictionary = _front_code(index, 12, coded_headers=True, paired_phones=True)
        header = self.header.copy()
        header[-3] = len(dictionary)
        end = header[-4] + len(dictionary)
        padding = bytes(-end % 8) if self.profile else b""
        if self.profile:
            header[-2] = end + len(padding)
        return HEADER.pack(*header) + self.prefix + dictionary + padding + self.profile


def compile_lexicon(library, base, output, compound_table=COMPOUND_TABLE):
    """Restore exceptions until a full isolated-word round agrees with the baseline."""
    if output.resolve() in (base.resolve(), library.resolve(), compound_table.resolve()):
        raise ValueError("Choose an output distinct from the input files")
    frontend = Frontend(library)
    lexicon = Lexicon(base.read_bytes())
    # Short spellings can also serve as initialisms and bases for many inflections.
    explicit = {word.encode() for word in EXTRA_LEXICON}
    # These spellings participate in the runtime's analysis of unseen compounds.
    parts = set(COMPOUND_ENTRY.findall(compound_table.read_bytes()))
    if not parts:
        raise ValueError(f"No compound entries in {compound_table}")
    explicit.update(parts)
    keep = {word for word in lexicon.entries if len(word) <= 4 or b"'" in word or word in explicit}
    if not keep:
        keep.add(next(iter(lexicon.entries)))
    reference = frontend.open(base)
    try:
        targets = {word: frontend.phones(reference, word) for word in lexicon.entries.keys() - keep}
    finally:
        frontend.lib.orator_close(reference)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "voice.ovox"
        by_length = defaultdict(list)
        for word in targets:
            by_length[len(word)].append(word)

        def restore_exceptions(words):
            packed = lexicon.pack(keep)
            staged.write_bytes(packed)
            voice = frontend.open(staged)
            try:
                exceptions = {word for word in words if frontend.phones(voice, word) != targets[word]}
            finally:
                frontend.lib.orator_close(voice)
            keep.update(exceptions)
            for word in exceptions:
                del targets[word]
            return packed, bool(exceptions)

        # A derived form can use pronunciation exceptions for shorter roots.
        # Establish those exceptions before testing the derived form.
        for length in sorted(by_length):
            restore_exceptions(by_length[length])
        packed, changed = restore_exceptions(targets)
        while changed:
            packed, changed = restore_exceptions(targets)
        staged.replace(output)
    new_size, = struct.unpack_from("<I", packed, 52)
    return len(lexicon.entries), len(keep), lexicon.dictionary_size, new_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Native Orator shared library")
    parser.add_argument("--compound-table", type=Path, default=COMPOUND_TABLE,
                        help="Generated compound data used to build the shared library")
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before, after, old_size, new_size = compile_lexicon(args.library, args.base, args.output, args.compound_table)
    print(f"Dictionary entries: {before:,} → {after:,}")
    print(f"Dictionary bytes: {old_size:,} → {new_size:,}")


if __name__ == "__main__":
    main()
