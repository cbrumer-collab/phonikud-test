"""Generate a slower, more deliberate Danish sample with VoxCPM2 (male Voice Design).

Speech is generated one sentence at a time so a fixed, natural pause can be
inserted between sentences, and each sentence's audio is time-stretched
(pitch preserved) to cut the speaking rate by ~17%, within the requested
15-20% range.
"""

import os

import librosa
import numpy as np
import soundfile as sf

from voxcpm import VoxCPM

VOICE_DESCRIPTION = (
    "A man in his forties with a clear, deep, professional and confident "
    "voice, speaking at a moderate pace"
)

SENTENCES = [
    "Mange tak, mine damer og herrer.",
    "Jeg har et par ting at fortælle jer her i aften om Dianetics.",
    "Det tager temmelig lang tid at fortælle alt hvad der er at fortælle om det.",
    "Det tog trods alt 15 år at udvikle det.",
    "Måske skulle jeg begynde med at fortælle jer hvordan det gik til at det blev udviklet.",
    "Folk spørger mig: \"Hvordan fik du i det hele taget idéen til Dianetics?\"",
]

SPEED_RATE = 0.83  # <1.0 slows playback down; ~17% slower speaking rate
PAUSE_SECONDS = 0.55  # natural pause inserted after each sentence

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "pretrained_models", "VoxCPM2")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "danish_demo_male_slow.wav")


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    model = VoxCPM.from_pretrained(MODEL_DIR, load_denoiser=False)
    sample_rate = model.tts_model.sample_rate
    pause = np.zeros(int(PAUSE_SECONDS * sample_rate), dtype=np.float32)

    segments = []
    for sentence in SENTENCES:
        wav = model.generate(
            text=f"({VOICE_DESCRIPTION}){sentence}",
            cfg_value=2.0,
            inference_timesteps=10,
            seed=7,
        )
        wav = librosa.effects.time_stretch(wav.astype(np.float32), rate=SPEED_RATE)
        segments.append(wav)
        segments.append(pause)

    full_wav = np.concatenate(segments)
    sf.write(OUTPUT_PATH, full_wav, sample_rate)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
