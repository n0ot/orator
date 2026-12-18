"""Generate the bounded lookup table used only for isolated Unicode scalars."""
from pathlib import Path
import re
import unicodedata as u
import struct


assert u.unidata_version == "17.0.0"
index = bytearray()
body = bytearray()
last = -1000
count = 0
previous = ""
for cp in range(128, 0x110000):
    name = u.name(chr(cp), "").lower()
    # Unified ideograph names are algorithmic. Read those as code points.
    if not name or name.startswith("cjk unified ideograph-"):
        continue
    name = re.sub(r"^(latin |greek )?(capital |small )?letter ", "", name)
    name = name.replace("-", " ").replace(" with ", " ")
    if cp - last > 255 or count == 32:
        index.extend(struct.pack("<II", cp, len(body)))
        count = 0
        previous = ""
        last = cp
    prefix = 0
    for a, b in zip(name, previous):
        if a != b:
            break
        prefix += 1
    tail = name[prefix:].encode("ascii")
    assert len(name) < 128
    body.extend(bytes((cp-last, prefix, len(tail))) + tail)
    count += 1
    previous = name
    last = cp

path = Path(__file__).resolve().parents[1] / "src/unicode_names.bin"
path.write_bytes(struct.pack("<I", len(index)//8) + index + body)
print(path.stat().st_size)
