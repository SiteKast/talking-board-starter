"""Record more words in the starter set's Boy voice.

The Boy voice is a made-up computer voice, not a recording of a real child.
It needs Qwen3-TTS, which is bigger and slower than the tool make_voice.py uses:
a download of about 4.5 GB from huggingface.co, about 10 GB of free memory,
and roughly 5 to 10 seconds a word without a graphics card.

pip install qwen-tts soundfile
python make_boy_voice.py --out new-voices "soccer practice" "Nana=Nanna"
Use "typed=spoken" when a word needs help with pronunciation.
Keep boy-reference.wav next to this file. Listen to every clip before you use it.
"""
import argparse, os, re
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_WORDS = ("Hi! I want to play outside with my friends. "
                   "Can I have some juice, please? It's my turn now.")
p = argparse.ArgumentParser()
p.add_argument('words', nargs='*')
p.add_argument('--list', help='text file with one phrase per line')
p.add_argument('--model', default='Qwen/Qwen3-TTS-12Hz-1.7B-Base', help='model name or folder')
p.add_argument('--out', default='new-voices')
o = p.parse_args()
words = o.words + ([x.strip() for x in open(o.list, encoding='utf-8') if x.strip()] if o.list else [])
key = lambda s: ' '.join(re.findall(r"[a-z0-9']+", s.lower()))

def finish(a):
    """Trim silence and even out the loudness. None means the clip came out empty."""
    e = np.convolve(np.abs(a), np.ones(240) / 240, 'same'); i = np.where(e > .0018)[0]
    if len(i) < 1500: return None
    s, t = max(0, i[0] - 900), min(len(a), i[-1] + 1500); a, e = a[s:t].copy(), e[s:t]
    a[:240] *= np.linspace(0, 1, 240); a[-600:] *= np.linspace(1, 0, 600)
    if (e > .02).sum() < 1000: return None
    a *= .12 / np.sqrt((a[e > .02] ** 2).mean()); m = np.abs(a).max()
    return a if m <= .95 else a / m * .95

model = Qwen3TTSModel.from_pretrained(o.model, device_map='cuda' if torch.cuda.is_available() else 'cpu',
                                      dtype=torch.bfloat16)
wave, rate = sf.read(os.path.join(HERE, 'boy-reference.wav'), dtype='float32')
voice = model.create_voice_clone_prompt(ref_audio=(wave, rate), ref_text=REFERENCE_WORDS)
os.makedirs(o.out, exist_ok=True)
failed = []
for w in words:
    typed, _, spoken = w.partition('=')
    text = (spoken or typed).rstrip('.!?'); text = text[0].upper() + text[1:] + '.'
    for attempt in range(4):
        torch.manual_seed(attempt)
        out, sr = model.generate_voice_clone(text=[text], language=['English'], voice_clone_prompt=voice,
            max_new_tokens=45 if len(text) < 17 else 80 + 2 * len(text), temperature=.5 if attempt < 2 else .8, top_p=.9,
            subtalker_temperature=.6)
        a = finish(np.asarray(out[0], dtype='float32'))
        if a is not None and len(a) / sr < .75 + .12 * len(text): break
        a = None
    if a is None: failed.append(typed); continue
    sf.write(os.path.join(o.out, key(typed) + '.wav'), a, sr, subtype='PCM_16')
print(f'{len(words) - len(failed)} recorded. Listen to each one. Not recorded:', ', '.join(failed) or 'none')
