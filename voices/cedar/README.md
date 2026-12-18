---
license: apache-2.0
language: [en]
base_model: hexgrad/Kokoro-82M
tags: [kokoro, text-to-speech]
---

# Cedar

Cedar is a warm, low-register American English male voice for [Kokoro v1.0](https://huggingface.co/hexgrad/Kokoro-82M). [Listen to the preview](preview.wav).

If you already run Kokoro, pass the local path `./am_cedar.pt` as the voice. The bare name `am_cedar` would attempt a lookup in the upstream catalog. Apps must support local PyTorch voice packs. The model and English frontend are separate dependencies.

## Try it with Python

From the unpacked directory, run these commands in a Python environment. The first use downloads Kokoro and English language resources.

```sh
python -m pip install "kokoro==0.9.4" soundfile
python demo.py
```

The demo writes `cedar.wav` in the current directory. To use your own text, edit the text in the demo or use this example.

```python
import numpy as np
import soundfile as sf
from kokoro import KPipeline

pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
speech = pipe("The rain has stopped. Shall we walk home?", voice="./am_cedar.pt")
sf.write("example.wav", np.concatenate([part.audio.numpy() for part in speech]), 24000)
```

## Voice details

The file is a single float32 tensor of shape `[510, 1, 256]`. Cedar retains the acoustic identity of Orator's original Solo48 v1. To approximate its delivery in standard Kokoro, we fitted length-dependent prosody values to the teacher's pitch, timing and energy predictions. Pitch varies with the text. The original contextual network and upper-band extension remain outside this pack. Stock Kokoro generates 24 kHz mono audio.

Cedar 1.0 is an independent community release under the [Apache License 2.0](LICENSE). Keep LICENSE and NOTICE with redistributed copies. See [NOTICE](NOTICE) for source and modification details.
