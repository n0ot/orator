# English pronunciation training

Run from the repository root in a Python environment with the compiler, cmudict,
NumPy, SciPy, PyTorch and scikit-learn. Use the WikipediaHomographData checkout
linked in THIRD_PARTY_NOTICES.md. Set WIKI_DATA to its data directory. The
alignment step uses fork on macOS or Linux. The commands below use nine workers.

```sh
export PYTHONPATH=compiler
d=compiler/training/pronunciation
python "$d/pool_context.py" "$WIKI_DATA" src/role_data.zig
python "$d/align_words.py"
seq 0 8 | xargs -P 9 -n 1 python "$d/wordnet.py"
python "$d/export_net.py" "$d/8.pt" src/spelling_data
zig fmt src/role_data.zig src/spelling_data.zig
zig build test test-student -Dlearned-spelling=true -j9
```

The contextual classifier shares features across headwords. Its regularization
and parameter count are selected by grouping validation by ambiguous word.
Only the train directory is read. Handwritten prompts supplement general prose.
The spelling model learns chunks aligned to individual letters from the first
CMUdict variant. A hash of the first five letters after simple suffix stripping
assigns related words to a common split. Split 1 selects checkpoints. Reserve
split 0 for evaluation. Measure exact matches against any listed pronunciation.
Model 8 uses a six-letter radius on each side and two 128-unit hidden layers.
Dense weights use signed bytes with a scale for each output channel. The Zig
runtime assigns a single primary stress and rolls back failed predictions.
Rebuild compact dictionaries after changing either model. See the main README.

## Compound recognition

Use the full lexicon that generated src/compound_data.zig. From the repository root:

```sh
python compiler/training/pronunciation/compound.py voices/orator_klatt.ovox src/join_data.zig
zig fmt src/join_data.zig
zig build test test-student -Dlearned-spelling=true -j9
```

The 64 shallow trees predict whether concatenating two dictionary pronunciations
reproduces the word's phones. Training uses CRC folds 3 through 9 with the
target fold removed from constituent statistics. Folds 1 and 2 are for
development. Reserve fold 0 for checking the splitter. The existing spelling
network has its own split, so this check cannot measure wholly unseen spelling.
Keep the feature order in compound.py and g2p.zig synchronized. The exported
log odds include the acceptance threshold. Established joins have priority.
Uncertain boundaries fall back to spelling. Repack the compact lexicon with
the matching native library after updating these weights.
