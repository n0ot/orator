"""Front-code formant and spectral dictionaries for OVOX v6 through v8."""
import argparse
from collections import Counter
from pathlib import Path
import struct
import tempfile


def pack_pronunciations(voice: bytearray) -> None:
    """Encode phone ID and stress together while preserving binary-search keys."""
    from .formant_table import PHONE

    count = struct.unpack_from("<I", voice, 12)[0]
    phone_off = struct.unpack_from("<I", voice, 32)[0]
    offset, size = struct.unpack_from("<II", voice, 48)
    if not 0 < count <= 42 or size < 4 or offset + size != len(voice):
        raise ValueError("Expected a base reader with a trailing pronunciation dictionary")
    ids = {PHONE.unpack_from(voice, phone_off + i * PHONE.size)[0].rstrip(b"\0"): i for i in range(count)}
    entries = struct.unpack_from("<I", voice, offset)[0]
    start = offset + (entries + 1) * 4
    if start > len(voice):
        raise ValueError("Truncated dictionary index")
    index = bytearray(struct.pack("<I", entries)) + bytearray(4 * entries)
    payload = bytearray()
    cursor = start
    for i in range(entries):
        original_offset = struct.unpack_from("<I", voice, offset + 4 + 4 * i)[0]
        if cursor != start + original_offset:
            raise ValueError("Unexpected dictionary entry offset")
        end = voice.index(b"\n", cursor)
        key, pronunciation = bytes(voice[cursor:end]).split(b"\t")
        struct.pack_into("<I", index, 4 + 4 * i, len(payload))
        payload.extend(key + b"\t")
        for token in pronunciation.split():
            stress = token[-1:] in (b"0", b"1", b"2")
            phone = token[:-1] if stress else token
            if phone not in ids:
                raise ValueError(f"Unknown dictionary phone {phone!r}")
            payload.append(128 + 3 * ids[phone] + (token[-1] - 48 if stress else 0))
        payload.append(10)
        cursor = end + 1
    if cursor != len(voice):
        raise ValueError("Trailing dictionary data")
    voice[offset:] = index + payload
    struct.pack_into("<I", voice, 52, len(index) + len(payload))


def _indexed_entries(blob):
    if len(blob) < 4:
        raise ValueError("Missing dictionary index")
    count, = struct.unpack_from("<I", blob)
    start = 4 + 4 * count
    if count == 0 or start >= len(blob):
        raise ValueError("Invalid dictionary index size")
    offsets = [entry[0] for entry in struct.iter_unpack("<I", blob[4:start])]
    if offsets[0] != 0:
        raise ValueError("Invalid first dictionary offset")
    for begin, end in zip(offsets, [*offsets[1:], len(blob) - start], strict=True):
        if not begin < end <= len(blob) - start or blob[start + end - 1] != 10:
            raise ValueError("Invalid dictionary record span")
        key, separator, phones = blob[start + begin:start + end - 1].partition(b"\t")
        if not separator or not key or not phones or any(code < 128 for code in phones):
            raise ValueError("Expected a nonempty word and packed pronunciation")
        yield key, phones


HEADER_CODES = 255
HEADER_TABLE_BYTES = HEADER_CODES * 3
PHONE_PAIR_CODES = 128
PHONE_PAIR_BYTES = PHONE_PAIR_CODES * 2


def _phone_pair_codes(blob):
    counts = Counter()
    for _, phones in _indexed_entries(blob):
        counts.update(zip(phones, phones[1:]))
    pairs = sorted(counts, key=lambda pair: (-counts[pair], pair))[:PHONE_PAIR_CODES]
    table = bytearray(PHONE_PAIR_BYTES)
    codes = {}
    for code, pair in enumerate(pairs):
        table[code * 2:code * 2 + 2] = bytes(pair)
        codes[pair] = code
    return table, codes


def _encode_phones(phones, codes):
    if not codes:
        return phones
    encoded = bytearray()
    i = 0
    while i + 1 < len(phones):
        left = phones[i]
        code = codes.get((left, phones[i + 1]))
        encoded.append(left if code is None else code)
        i += 1 if code is None else 2
    encoded.extend(phones[i:])
    return encoded


def _decode_phones(phones, table):
    decoded = bytearray()
    for code in phones:
        if code >= PHONE_PAIR_CODES:
            decoded.append(code)
        elif table and min(pair := table[code * 2:code * 2 + 2]) >= PHONE_PAIR_CODES:
            decoded.extend(pair)
        else:
            raise ValueError("Invalid dictionary pronunciation code")
    if len(decoded) > 255:
        raise ValueError("Expanded pronunciation exceeds 255 phones")
    return decoded


def _front_entries(blob, block_size, pairs=None):
    if not 1 <= block_size <= 32:
        raise ValueError("Block size must be from 1 through 32")
    last = b""
    for index, (key, phones) in enumerate(_indexed_entries(blob)):
        if key <= last or len(key) > 255 or len(phones) > 255:
            raise ValueError("Expected sorted, unique keys and entries up to 255 bytes per field")
        phones = _encode_phones(phones, pairs)
        shared = 0
        if index % block_size:
            for a, b in zip(last, key):
                if a != b:
                    break
                shared += 1
        suffix = key[shared:]
        yield index, bytes((shared, len(suffix), len(phones))), suffix, phones
        last = key


def _front_code(blob, block_size, coded_headers=False, paired_phones=False):
    offsets = bytearray()
    records = bytearray()
    codes = {}
    table = bytearray()
    pair_table, pairs = _phone_pair_codes(blob) if paired_phones else (b"", None)
    if coded_headers:
        histogram = Counter(lengths for index, lengths, _, _ in _front_entries(blob, block_size, pairs)
                            if index % block_size)
        for index, (lengths, _) in enumerate(histogram.most_common(HEADER_CODES)):
            codes[lengths] = index
            table.extend(lengths)
        table.extend(bytes(HEADER_TABLE_BYTES - len(table)))
    for index, lengths, suffix, phones in _front_entries(blob, block_size, pairs):
        if index % block_size == 0:
            offsets.extend(struct.pack("<I", len(records)))
            records.extend(lengths)
        elif coded_headers:
            code = codes.get(lengths, HEADER_CODES)
            records.append(code)
            if code == HEADER_CODES:
                records.extend(lengths)
        else:
            records.extend(lengths)
        records.extend(suffix)
        records.extend(phones)
    return pair_table + blob[:4] + struct.pack("<I", block_size) + table + offsets + records


def _restore_index(blob, coded_headers=False, paired_phones=False):
    pair_table = b""
    if paired_phones:
        if len(blob) < PHONE_PAIR_BYTES:
            raise ValueError("Truncated pronunciation-pair table")
        pair_table, blob = blob[:PHONE_PAIR_BYTES], blob[PHONE_PAIR_BYTES:]
    if len(blob) < 8:
        raise ValueError("Missing front-coded dictionary header")
    count, block_size = struct.unpack_from("<II", blob)
    if not count or not 1 <= block_size <= 32:
        raise ValueError("Invalid front-coded dictionary header")
    blocks = (count + block_size - 1) // block_size
    index_start = 8 + (HEADER_TABLE_BYTES if coded_headers else 0)
    start = index_start + 4 * blocks
    if start >= len(blob):
        raise ValueError("Truncated dictionary index")
    offsets = [entry[0] for entry in struct.iter_unpack("<I", blob[index_start:start])]
    if offsets[0] != 0:
        raise ValueError("Invalid first dictionary block offset")
    index = bytearray(blob[:4])
    records = bytearray()
    last = b""
    for i, (begin, end) in enumerate(zip(offsets, [*offsets[1:], len(blob) - start], strict=True)):
        if not begin < end <= len(blob) - start:
            raise ValueError("Invalid dictionary block span")
        cursor, stop = start + begin, start + end
        prior = b""
        for entry in range(min(block_size, count - i * block_size)):
            code = HEADER_CODES
            if coded_headers and entry:
                if cursor == stop:
                    raise ValueError("Truncated dictionary header code")
                code = blob[cursor]
                cursor += 1
            if code == HEADER_CODES:
                if stop - cursor < 3:
                    raise ValueError("Truncated dictionary record")
                prefix, suffix, phones = blob[cursor:cursor + 3]
                cursor += 3
            else:
                fields = 8 + 3 * code
                prefix, suffix, phones = blob[fields:fields + 3]
            next_entry = cursor + suffix + phones
            if prefix > len(prior) or not suffix or not phones or prefix + suffix > 255 or next_entry > stop:
                raise ValueError("Invalid dictionary record")
            key = prior[:prefix] + blob[cursor:cursor + suffix]
            pronunciation = _decode_phones(blob[cursor + suffix:next_entry], pair_table)
            if key <= last:
                raise ValueError("Invalid dictionary order or pronunciation")
            index.extend(struct.pack("<I", len(records)))
            records.extend(key + b"\t" + pronunciation + b"\n")
            prior = last = key
            cursor = next_entry
        if cursor != stop:
            raise ValueError("Unexpected bytes at the end of a dictionary block")
    return index + records


def convert(data, block_size=8, restore=False, *, coded_headers=False, paired_phones=False):
    if len(data) < 64 or data[:4] != b"OVOX":
        raise ValueError("Expected an OVOX voice")
    old_version, = struct.unpack_from("<I", data, 4)
    coded_headers = coded_headers or paired_phones
    version = 8 if paired_phones else 7 if coded_headers else 6
    has_acoustics = struct.unpack_from("<II", data, 56) != (0, 0)
    if not restore and old_version == 2 and has_acoustics:
        raise ValueError("Expected an OVOX v2 formant voice without acoustic sections")
    if not restore and not has_acoustics and (old_version == 2 or 6 <= old_version <= 8):
        compact = bytearray(data)
        if old_version == 2:
            pack_pronunciations(compact)
        offset, size = struct.unpack_from("<II", compact, 48)
        if offset < 64 or not size or offset + size != len(compact):
            raise ValueError("Expected a trailing pronunciation dictionary")
        indexed = compact[offset:] if old_version == 2 else _restore_index(compact[offset:], old_version >= 7, old_version == 8)
        converted = _front_code(indexed, block_size, coded_headers, paired_phones)
        result = compact[:offset] + converted
        struct.pack_into("<I", result, 4, version)
        struct.pack_into("<I", result, 52, len(converted))
        return result
    expected = (6, 7, 8) if restore else (5, 6, 7, 8)
    if old_version not in expected:
        raise ValueError("Expected a compatible OVOX spectral voice")
    offset, size, acoustic, acoustic_size = struct.unpack_from("<IIII", data, 48)
    end = offset + size
    aligned_end = (end + 3) & ~3
    if offset < 64 or not size or not acoustic_size or acoustic != aligned_end or acoustic + acoustic_size != len(data):
        raise ValueError("Expected a dictionary immediately before the acoustic section")
    if any(data[end:acoustic]):
        raise ValueError("Expected zero padding before the acoustic section")
    indexed = data[offset:end] if old_version == 5 else _restore_index(data[offset:end], old_version >= 7, old_version == 8)
    converted = indexed if restore else _front_code(indexed, block_size, coded_headers, paired_phones)
    result = bytearray(data[:offset])
    result.extend(converted)
    result.extend(bytes(-len(result) % 4))
    struct.pack_into("<I", result, 4, 5 if restore else version)
    struct.pack_into("<II", result, 52, len(converted), len(result))
    result.extend(data[acoustic:])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-size", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore-v5", action="store_true")
    mode.add_argument("--coded-headers", action="store_true", help="Write the more compact OVOX v7 format.")
    mode.add_argument("--paired-phones", action="store_true", help="Write OVOX v8 with one-byte codes for common phone pairs.")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Write the converted voice to a separate file")
    try:
        converted = convert(args.source.read_bytes(), args.block_size, args.restore_v5,
                            coded_headers=args.coded_headers, paired_phones=args.paired_phones)
    except ValueError as exc:
        parser.error(str(exc))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / args.output.name
        temporary.write_bytes(converted)
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
