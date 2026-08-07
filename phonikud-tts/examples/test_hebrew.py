"""
uv run examples/test_hebrew.py
"""
import re
import numpy as np
from phonikud_tts import Phonikud, phonemize, Piper
import soundfile as sf

# length_scale=1 is normal speed; higher values stretch phoneme durations.
# The model's duration scaling isn't perfectly linear (there's a fixed
# start/end padding that doesn't stretch), so 1.2 was picked empirically
# to yield ~10% more total speech duration than length_scale=1.0 on this text
LENGTH_SCALE = 1.2
# Extra silence inserted after each sentence, on top of whatever
# pause the model already produces for the sentence-final period
SENTENCE_PAUSE_SECONDS = 0.3

phonikud = Phonikud('phonikud-1.0.int8.onnx')
piper = Piper('tts-model.onnx', 'tts-model.config.json')

# Plain (unvocalized) Hebrew text
text = """כאשר אנו שוקלים את ההקשר המלא של מה שהתרחש בשנים האחרונות, מתברר כי נדרשים מאמץ מתמשך, משמעת וסבלנות כדי להשיג תוצאות מתמשכות.
זה חשוב.

עיינו בדוח שהוכן על ידי מייקל אנדרסון והוצג בוושינגטון.

נמשיך בזהירות ובשיקול דעת.
"""
# Note: "Michael Anderson" is written in Hebrew transliteration
# (מייקל אנדרסון) instead of Latin script. The Hebrew phonemizer/TTS
# pipeline doesn't handle embedded English text well (it garbled the
# Latin spelling into something like "ihael nderson"); spelling foreign
# names phonetically in Hebrew script lets Phonikud/Piper pronounce them
# correctly.

# Phonemize text
with_diacritics = phonikud.add_diacritics(text)
print("=== Original text ===")
print(text)
print("=== Text with diacritics added ===")
print(with_diacritics)

phonemes = phonemize(with_diacritics)
print("=== Phonemes ===")
print(phonemes)

# Split into sentences on sentence-final punctuation (still present in the
# phoneme string) so we can insert an explicit pause between each one
sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', phonemes.strip()) if s.strip()]

sample_rate = piper.sample_rate
silence = np.zeros(int(SENTENCE_PAUSE_SECONDS * sample_rate), dtype=np.float32)

chunks = []
for i, sentence in enumerate(sentences):
    samples, sample_rate = piper.create(sentence, is_phonemes=True, length_scale=LENGTH_SCALE)
    chunks.append(samples)
    if i != len(sentences) - 1:
        chunks.append(silence)

audio = np.concatenate(chunks)
sf.write('audio.wav', audio, sample_rate)
print(f"Created audio.wav ({len(sentences)} sentences, length_scale={LENGTH_SCALE}, "
      f"{SENTENCE_PAUSE_SECONDS}s pause between sentences)")
