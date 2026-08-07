"""
uv run examples/test_hebrew.py
"""
from phonikud_tts import Phonikud, phonemize, Piper
import soundfile as sf


phonikud = Phonikud('phonikud-1.0.int8.onnx')
piper = Piper('tts-model.onnx', 'tts-model.config.json')

# Plain (unvocalized) Hebrew text
text = """כאשר אנו שוקלים את ההקשר המלא של מה שהתרחש בשנים האחרונות, מתברר כי נדרשים מאמץ מתמשך, משמעת וסבלנות כדי להשיג תוצאות מתמשכות.
זה חשוב.

עיינו בדוח שהוכן על ידי Michael Anderson והוצג בוושינגטון.

נמשיך בזהירות ובשיקול דעת.
"""

# Phonemize text
with_diacritics = phonikud.add_diacritics(text)
print("=== Original text ===")
print(text)
print("=== Text with diacritics added ===")
print(with_diacritics)

phonemes = phonemize(with_diacritics)
print("=== Phonemes ===")
print(phonemes)

# Create audio
samples, sample_rate = piper.create(phonemes, is_phonemes=True)
sf.write('audio.wav', samples, sample_rate)
print("Created audio.wav")
