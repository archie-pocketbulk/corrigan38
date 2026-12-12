"""Speech to text (docs/MODEL.md): the log-mel front end and the numpy reference of the speech
model. The trainer, the Modal voices and eval all use these functions."""

import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import lexicon, reference, sizing
from .spoken_numbers import digits_to_words, words_to_digits

RATE = 16000
WINDOW = 400
HOP = 160
FFT = 512
MELS = 40
STACK = 4
SILENCE = 1e-6
# frames of silence heard after the speech: a causal model writes a word just after it ends
TAIL = 30
# every clip is shifted so its LOUDEST frames (mean ln mel power) sit at LEVEL, so a quiet
# microphone sounds like the training audio; the loudest, so silence around a word cannot move it
LEVEL = 0.5
LOUDEST = 10
# Digital silence and steady test tones can otherwise be levelled into commands.
MIN_PEAK_RANGE = 0.01
# the voice whose words-alone pronunciations are the targets of real recorded words
AMERICAN = "en_US-libritts_r-medium"
# the NATO alphabet, for spelling a word the model does not know
NATO = {
    word: word[0]
    for word in "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split()
}
# the Piper voices that read the training audio, and how many speakers each has: American,
# British and Irish, Scottish, Canadian and Indian, and English as a second language
VOICES = {
    "en_US-libritts_r-medium": 904,
    "en_GB-vctk-medium": 109,
    "en_US-l2arctic-medium": 24,
    "en_US-arctic-medium": 18,
    "en_GB-aru-medium": 12,
    "en_GB-semaine-medium": 4,
}
F32 = np.float32
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


@dataclass
class Listener:
    model: reference.Model
    projection: np.ndarray
    gamma: F32
    lexicon: lexicon.Lexicon


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_filters() -> np.ndarray:
    """[MELS][FFT/2+1] triangles, evenly spaced on the HTK mel scale from 20 to 7600 Hz."""
    edges = 700 * (10 ** (np.linspace(hz_to_mel(20), hz_to_mel(7600), MELS + 2) / 2595) - 1)
    bins = np.arange(FFT // 2 + 1) * RATE / FFT
    rising = (bins - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    falling = (edges[2:, None] - bins) / (edges[2:, None] - edges[1:-1, None])
    return np.maximum(0, np.minimum(rising, falling)).astype(F32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """[frames][MELS] log mel power of 16 kHz audio in [-1, 1], one frame every 10 ms."""
    count = max(0, 1 + (len(audio) - WINDOW) // HOP)
    starts = np.arange(count)[:, None] * HOP + np.arange(WINDOW)
    power = np.abs(np.fft.rfft(audio[starts] * np.hanning(WINDOW), FFT)) ** 2
    return np.log(power @ mel_filters().T + SILENCE).astype(F32)


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    """Audio at `rate` Hz turned into 16 kHz audio, cutting everything above 8 kHz."""
    count = round(len(audio) * RATE / rate)
    if count == 0:
        return np.empty(0, F32)
    spectrum = np.fft.rfft(audio)[: count // 2 + 1]
    return (np.fft.irfft(spectrum, count) * count / len(audio)).astype(F32)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        if wav.getsampwidth() != 2:
            raise SystemExit(f"{path} is not 16-bit PCM: save it as a 16-bit WAV file")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
        audio = samples.reshape(-1, wav.getnchannels()).mean(1).astype(F32) / 32768
        rate = wav.getframerate()
    return audio if rate == RATE else resample(audio, rate)


def spoken_words(text: str) -> list[str]:
    """The words a speaker says, numbers as words: "Volume 56!" is volume fifty six."""
    return WORD.findall(digits_to_words(text).lower())


def as_transcript(text: str) -> str:
    """The text as speech to text writes it: lower case, no punctuation, numbers in digits."""
    return words_to_digits(" ".join(spoken_words(text)))


def stacked(mels: np.ndarray) -> np.ndarray:
    """One model step per STACK frames: [steps][STACK * MELS]."""
    return mels[: len(mels) // STACK * STACK].reshape(-1, STACK * MELS)


def load(model_file: Path, lexicon_file: Path) -> Listener:
    """speech/model.bin: a model.bin whose embedding rows are the CTC head, then the projection."""
    blob = model_file.read_bytes()
    model = reference.load(blob)
    d = model.config["d"]
    take = reference.reader(blob, sizing.file_bytes(model.config))
    gamma = take(F32, 1)[0]
    projection = reference.unpack_ternary(take(np.uint8, d * STACK * MELS // 4), d, STACK * MELS)
    search = lexicon.build(json.loads(lexicon_file.read_text()))
    return Listener(model, projection, gamma, search)


def read_part(path: Path, *, compact: bool = False) -> list[np.ndarray]:
    """The clips of one part the voices wrote: float16 frames end to end, and their lengths."""
    with np.load(path) as part:
        mels, lengths = part["mels"], part["lengths"]
    if not compact:
        mels = mels.astype(F32, copy=False)
    return np.split(mels, np.cumsum(lengths)[:-1])


def levelled(mels: np.ndarray) -> np.ndarray:
    """Shifted so the mean energy of the LOUDEST frames is LEVEL. The silent tail is log SILENCE,
    the lowest a frame can be, so it is never among them while the clip has sound."""
    loud = np.sort(mels.mean(1))[-LOUDEST:].mean()
    return mels + (LEVEL - loud)


def step_logits(listener: Listener, mels: np.ndarray, kv8: bool = True) -> np.ndarray:
    """[steps][V] logits; class 0 is the CTC blank and class n is phoneme n of the lexicon."""
    cache = reference.new_cache(listener.model)
    rows = []
    for pos, frame in enumerate(stacked(levelled(mels))[: listener.model.config["T"]]):
        x = reference.ternary_matvec(listener.projection, listener.gamma, frame)
        rows.append(reference.step_from(listener.model, cache, x, pos, kv8))
    return np.array(rows).reshape(-1, listener.model.config["V"])


def longest(listener: Listener) -> float:
    """The seconds of audio the model hears at once, leaving room for the silent tail."""
    return (listener.model.config["T"] * STACK - TAIL) * HOP / RATE


def transcribe(listener: Listener, mels: np.ndarray) -> str:
    seconds = len(mels) * HOP / RATE
    if seconds > longest(listener):
        limit = f"the speech model hears at most {longest(listener):.1f} s"
        raise SystemExit(f"the clip is {seconds:.1f} s, but {limit}: say it in a shorter clip")
    if not len(mels) or np.ptp(mels.max(1)) < MIN_PEAK_RANGE:
        return ""
    tail = np.full((TAIL, MELS), np.log(SILENCE), F32)
    logits = step_logits(listener, np.concatenate([mels, tail]))
    peak = logits.max(1, keepdims=True)
    log_probs = logits - peak - np.log(np.exp(logits - peak).sum(1, keepdims=True))
    return " ".join(lexicon.decode(listener.lexicon, log_probs))


def spelled(text: str) -> str:
    """Each run of two or more NATO alphabet words as the word it spells: bravo alpha tango is
    bat. One alone stays a word, as golf or victor may be."""
    out: list[str] = []
    run: list[str] = []
    for word in [*text.split(), ""]:
        if word in NATO:
            run.append(word)
            continue
        out += ["".join(NATO[w] for w in run)] if len(run) > 1 else run
        out += [word] if word else []
        run = []
    return " ".join(out)


def hear(listener: Listener, audio: np.ndarray, rate: int) -> str:
    """What a clip says, as the text model reads it: numbers in digits, spellings as words."""
    if not len(audio):
        return ""
    audio = audio if rate == RATE else resample(audio, rate)
    return words_to_digits(spelled(transcribe(listener, log_mel(audio))))
