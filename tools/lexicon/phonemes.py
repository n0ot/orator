"""Canonical ARPAbet phoneme inventory, broad classes, and Kokoro Misaki IPA mapping."""

from __future__ import annotations

PHONEMES: list[str] = [
    "SIL",
    "SP",
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]

PHONEME_TO_ID: dict[str, int] = {p: i for i, p in enumerate(PHONEMES)}

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
PLOSIVES = {"P", "B", "T", "D", "K", "G", "CH", "JH"}
FRICATIVES = {"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"}
NASALS = {"M", "N", "NG"}


def phoneme_class(name: str) -> int:
    """Matches src/g2p.zig phonemeClass()."""
    u = name.upper()
    if u in ("", "SIL", "SP"):
        return 0
    if u in VOWELS:
        return 1
    if u in PLOSIVES:
        return 2
    if u in FRICATIVES:
        return 3
    if u in NASALS:
        return 4
    return 5


# Kokoro (Misaki en-us) IPA token -> canonical ARPAbet symbol.
# Misaki uses single-char symbols for diphthongs and affricates:
#   A=EY, I=AY, O=OW, W=AW, Y=OY, ʧ=CH, ʤ=JH, ɾ=flap(D/T), ᵻ=IH, ᵊ=AH
KOKORO_IPA_TO_ARPA: dict[str, str] = {
    "ɑ": "AA",
    "a": "AA",
    "æ": "AE",
    "ʌ": "AH",
    "ə": "AH",
    "ɐ": "AH",
    "ᵊ": "AH",
    "ɔ": "AO",
    "W": "AW",
    "I": "AY",
    "b": "B",
    "ʧ": "CH",
    "d": "D",
    "ɾ": "D",
    "T": "D",  # Kokoro encodes the American English alveolar tap as uppercase T.
    "ð": "DH",
    "ɛ": "EH",
    "ɜ": "ER",
    "ɝ": "ER",
    "ɚ": "ER",
    "A": "EY",
    "f": "F",
    "ɡ": "G",
    "g": "G",
    "h": "HH",
    "ɪ": "IH",
    "ᵻ": "IH",
    "i": "IY",
    "ʤ": "JH",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "ŋ": "NG",
    "O": "OW",
    "Y": "OY",
    "p": "P",
    "ɹ": "R",
    "r": "R",
    "s": "S",
    "ʃ": "SH",
    "t": "T",
    "θ": "TH",
    "ʊ": "UH",
    "u": "UW",
    "v": "V",
    "w": "W",
    "j": "Y",
    "z": "Z",
    "ʒ": "ZH",
    ",": "SP",
    ";": "SP",
    ":": "SP",
    ".": "SIL",
    "!": "SIL",
    "?": "SIL",
    "—": "SP",
    "…": "SIL",
}
