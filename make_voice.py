"""Record more words in the starter set's Girl, Woman and Man voices.
The Boy voice comes from a different tool: see make_boy_voice.py.

pip install kokoro-onnx sherpa-onnx pedalboard scipy soundfile
Put these in one folder:
  kokoro-v1.0.onnx, voices-v1.0.bin   (github.com/thewh1teagle/kokoro-onnx, release model-files-v1.0)
  sherpa-onnx-whisper-tiny.en/, sherpa-onnx-whisper-small.en/   (github.com/k2-fsa/sherpa-onnx, release asr-models)

python make_voice.py --models DIR --voice Girl --out new-voices "soccer practice" "Nana=Nanna"
Use "typed=spoken" when a word needs help with pronunciation.
"""
import argparse, difflib, os, re
import numpy as np, pedalboard, sherpa_onnx, soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

# starter voice: (Kokoro voices to blend, semitones to raise it, formant shift, tempo)
VOICES = {
    'Girl': ({'af_heart': 1}, 3.4, 1.06, .92),
    'Woman': ({'af_heart': 1}, 0, 1, 1),
    'Man': ({'am_michael': 1}, 0, 1, 1),
}
p = argparse.ArgumentParser()
p.add_argument('words', nargs='*')
p.add_argument('--list', help='text file with one phrase per line')
p.add_argument('--models', default='.')
p.add_argument('--voice', choices=VOICES, default='Girl')
p.add_argument('--out', default='new-voices')
o = p.parse_args()
words = o.words + ([x.strip() for x in open(o.list, encoding='utf-8') if x.strip()] if o.list else [])
blend, semis, formant, tempo = VOICES[o.voice]
K = Kokoro(os.path.join(o.models, 'kokoro-v1.0.onnx'), os.path.join(o.models, 'voices-v1.0.bin'))
style = sum(K.get_voice_style(v) * share for v, share in blend.items())

def recognizer(size):
    d = os.path.join(o.models, f'sherpa-onnx-whisper-{size}.en', f'{size}.en-')
    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=d + 'encoder.int8.onnx', decoder=d + 'decoder.int8.onnx', tokens=d + 'tokens.txt', num_threads=2)

tiny, small = recognizer('tiny'), recognizer('small')
key = lambda s: ' '.join(re.findall(r"[a-z0-9']+", s.lower()))
flat = lambda s: ''.join(re.findall('[a-z0-9]+', s.lower()))
sound = lambda s: re.sub(r'[^a-zɐ-ʯæðŋθ]', '', K.tokenizer.phonemize(re.sub(r"[^\w' ]", '', s), 'en-us'))

def score(want, heard):
    a, b = sound(want), sound(heard)
    return 1 if flat(want) == flat(heard) or a == b else .99 * difflib.SequenceMatcher(None, a, b).ratio()

def hear(r, a):
    b = resample_poly(np.concatenate([np.zeros(8400), a, np.zeros(12000)]), 2, 3).astype('f')
    s = r.create_stream(); s.accept_waveform(16000, b); r.decode_stream(s)
    return s.result.text.strip()

def young(a):
    b = resample_poly(a, 100, round(100 * formant)).astype('f')
    return pedalboard.time_stretch(b, 24000, stretch_factor=tempo / formant,
        pitch_shift_in_semitones=semis - 12 * np.log2(formant), high_quality=True, preserve_formants=True)[0]

def finish(a):
    e = np.convolve(np.abs(a), np.ones(240) / 240, 'same'); i = np.where(e > .0018)[0]
    s, t = max(0, i[0] - 900), min(len(a), i[-1] + 1500); a, e = a[s:t].copy(), e[s:t]
    a[:240] *= np.linspace(0, 1, 240); a[-600:] *= np.linspace(1, 0, 600)
    a *= .12 / np.sqrt((a[e > .02] ** 2).mean()); m = np.abs(a).max()
    return a if m <= .95 else a / m * .95

os.makedirs(o.out, exist_ok=True)
unsure = []
for w in words:
    typed, _, spoken = w.partition('=')
    text = (spoken or typed).rstrip('.!?'); text = text[0].upper() + text[1:]
    best = None
    for n, (end, speed) in enumerate((('.', .95), ('!', .92))):
        a = K.create(text + end, voice=style, speed=speed, lang='en-us', trim=False)[0].squeeze()
        a = finish(young(a) if semis else a)
        r = score(text, hear(tiny, a)) if n == 0 else 0
        if r < 1: r = score(text, hear(small, a))
        if best is None or r > best[0]: best = (r, a)
        if r == 1: break
    sf.write(os.path.join(o.out, key(typed) + '.wav'), best[1], 24000, subtype='PCM_16')
    if best[0] < 1: unsure.append(typed)
print(f'{len(words)} recorded. Listen to these yourself:', ', '.join(unsure) or 'none')
