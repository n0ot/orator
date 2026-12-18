# Orator Tools

Curated scripts for improving Orator's pronunciation frontend, Unicode character tables, and compact 7-bit neural/DSP voices.

## Layout

- `unicode_names.py` — Regenerates `src/unicode_names.bin` from the Python `unicodedata` database.
- `lexicon/` — Dictionary compaction, LTS decision-tree training, homograph disambiguation, compound splitting, and OVOX v8 dictionary packing.
- `pronunciation/` — Context-pooled learned spelling and compound-boundary training utilities.
- `train/` — Self-contained PyTorch architecture (`WideStudent` + `HybridVocos88` + 7-bit STE QAT + multi-period/multi-resolution GAN discriminators), prosody distillation, objective WAV loudness/quality auditing, and `ORV3` binary weight export.

## Exporting a trained checkpoint

```sh
python3 tools/train/export_weights.py path/to/checkpoint.pt voices/cedar/orator_cedar.bin
```

## Auditing synthesized audio

```sh
python3 tools/train/audit.py output.wav
```
