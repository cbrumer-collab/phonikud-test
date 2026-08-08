"""Generate a Danish speech sample with VoxCPM2 using Voice Design for a male voice."""

import os

import soundfile as sf

from voxcpm import VoxCPM

VOICE_DESCRIPTION = (
    "A man in his forties with a clear, deep, professional and confident "
    "voice, speaking at a moderate pace"
)

TEXT = (
    "Mange tak, mine damer og herrer. Jeg har et par ting at fortælle jer her "
    "i aften om Dianetics. Det tager temmelig lang tid at fortælle alt hvad "
    "der er at fortælle om det. Det tog trods alt 15 år at udvikle det. Måske "
    "skulle jeg begynde med at fortælle jer hvordan det gik til at det blev "
    "udviklet. Folk spørger mig: \"Hvordan fik du i det hele taget idéen til "
    "Dianetics?\""
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "pretrained_models", "VoxCPM2")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "danish_demo_male.wav")


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    model = VoxCPM.from_pretrained(MODEL_DIR, load_denoiser=False)

    wav = model.generate(
        text=f"({VOICE_DESCRIPTION}){TEXT}",
        cfg_value=2.0,
        inference_timesteps=10,
        seed=7,
    )
    sf.write(OUTPUT_PATH, wav, model.tts_model.sample_rate)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
