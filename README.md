# Talking board starter set

Free everyday pictures and recorded words for making a talking picture board. They go with the [Talking board prompt](https://claude.ai/artifact/NYsNpvusF5EM4kd1dVP27w).

- `pictures.zip`: everyday pictures, 400 x 400 PNG. The same files are in `pictures/`.
- `voices-girl.zip`, `voices-boy.zip`, `voices-woman.zip`, `voices-man.zip`: recorded words, one WAV per phrase (24 kHz, mono, 16-bit).
- `voices-boy-more.zip` and `words-boy-more.txt`: hundreds of extra everyday words in the Boy voice, and the list of them.
- `samples/`: a short sample of each voice.
- `words.txt`: the phrases every voice has, one per line.
- `check-by-ear.txt`: words the automatic checker was not sure about. In each voice zip they sit in a `check-by-ear` folder. Listen before using them.
- `make_voice.py`: records more words in the Girl, Woman and Man voices.
- `make_boy_voice.py` and `boy-reference.wav`: record more words in the Boy voice. This needs a much bigger download from huggingface.co, so it may not work in a regular Claude chat. Without it, new words can't match the Boy voice.

A file name is the phrase in lowercase, with only letters, numbers, apostrophes and single spaces. "I want" is `i want.wav`. In `pictures/`, spaces and apostrophes are dashes.

The Girl, Woman and Man voices are computer voices made with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0). The Boy voice is a made-up computer voice made with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0), and `boy-reference.wav` is computer-made too. None of them are recordings of real children or adults. No one has listened to every clip, so please check them before use.

This is a computer learning companion. It does not replace an AAC device or app, or advice from a speech therapist.

Picture licenses are in `PICTURE-CREDITS.txt`. Please keep that file with the pictures.

This page is for the template files only. It never holds a family's names, photos, words or boards. Please don't post any here.
