"""Render Cedar from a local voice file with the stock Kokoro pipeline."""
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline


def main():
    voice = Path(__file__).with_name("am_cedar.pt")
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    text = (
        "The first thing I noticed was the light. Someone had left a lamp "
        "burning in the upstairs window, and a narrow strip of gold fell across the snow. "
        "I set down my suitcase and reached for the bell. "
        "Before I could ring it, the door swung open."
    )
    chunks = [result.audio.numpy() for result in pipeline(text, voice=str(voice))]
    sf.write("cedar.wav", np.concatenate(chunks), 24000)


if __name__ == "__main__":
    main()
