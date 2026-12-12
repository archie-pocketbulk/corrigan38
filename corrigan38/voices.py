"""Training audio for speech to text: Piper reads each line in one of its American (LibriTTS-R)
or British (VCTK) voices on Modal CPUs. The log-mel frames stay in the Modal Volume; the phonemes
Piper spoke come back. Needs `uv sync --extra modal` and a Modal token. Piper (GPL-3.0) is
installed only in the Modal image, never in this package."""

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import modal
import numpy as np

from . import speech
from .modal_gpu import AUDIO, audio, has_token
from .speech import VOICES

if TYPE_CHECKING:
    # the container has no httpx, which llm imports
    from .llm import Meter

CPUS = 1
MEMORY_MB = 2048
IN_FLIGHT = 64
# Modal's list prices for the cores and memory, plus start-up time each part may pay for
PER_SECOND = CPUS * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
START_SECONDS = 30
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("piper-tts==1.8.0", "numpy")
    .run_commands(
        *[f"python -m piper.download_voices {name} --data-dir /voices" for name in VOICES]
    )
    .add_local_python_source("corrigan38")
)
app = modal.App("corrigan38-voices", image=image)


def load_voice(name: str):
    from piper import PiperVoice

    return PiperVoice.load(f"/voices/{name}.onnx")


def phonemes_of(voice, text: str) -> str:
    return " ".join("".join(sentence) for sentence in voice.phonemize(text))


def save_part(name: str, clips: list[np.ndarray]) -> list[int]:
    """Writes AUDIO/name.npz, the clips' frames end to end, and returns their lengths."""
    lengths = [len(clip) for clip in clips]
    np.savez(f"{AUDIO}/{name}.npz", mels=np.concatenate(clips).astype(np.float16), lengths=lengths)
    audio.commit()
    return lengths


@app.function(
    cpu=CPUS, memory=MEMORY_MB, timeout=3600, scaledown_window=10, volumes={AUDIO: audio}
)
def speak_part(name: str, lines: list[dict]) -> tuple[dict, float]:
    """Writes AUDIO/name.npz with the frames of every line; returns the clip lengths, the
    phonemes Piper spoke for each line, and the seconds it took."""
    from piper import SynthesisConfig

    started = time.time()
    loaded: dict = {}
    clips, phonemes = [], []
    for line in lines:
        if line["voice"] not in loaded:
            loaded[line["voice"]] = load_voice(line["voice"])
        voice = loaded[line["voice"]]
        config = SynthesisConfig(
            speaker_id=line["speaker"],
            length_scale=line["length"],
            noise_scale=line["noise"],
            noise_w_scale=line["noise_w"],
        )
        chunks = list(voice.synthesize(line["text"], syn_config=config))
        audio_samples = np.concatenate([chunk.audio_float_array for chunk in chunks])
        clips.append(speech.log_mel(speech.resample(audio_samples, chunks[0].sample_rate)))
        phonemes.append(" ".join("".join(chunk.phonemes) for chunk in chunks))
    return {"lengths": save_part(name, clips), "phonemes": phonemes}, time.time() - started


@app.function(cpu=CPUS, memory=MEMORY_MB, timeout=600)
def pronounce_words(name: str, words: list[str]) -> list[str]:
    voice = load_voice(name)
    return [phonemes_of(voice, word) for word in words]


def modal_errors(error: Exception) -> SystemExit:
    if isinstance(error, modal.exception.AuthError):
        return SystemExit(f"Modal refused the token in .env: {error}")
    return SystemExit(f"Modal said: {error}")


def speak(parts: dict[Path, list[dict]], meter: "Meter") -> None:
    """Speaks each part into the Volume and writes its lengths and phonemes to its path, a .json
    named like the audio, IN_FLIGHT parts at once, within the meter."""
    if not has_token():
        raise SystemExit("no Modal token: fill MODAL_TOKEN_ID= and MODAL_TOKEN_SECRET= in .env")
    jobs = list(parts.items())
    lines = sum(len(chunk) for _, chunk in jobs)
    print(f"Piper reads {lines} lines on Modal (the first run also builds its image)", flush=True)
    started = time.time()
    try:
        with app.run():
            for start in range(0, len(jobs), IN_FLIGHT):
                if meter.spent(IN_FLIGHT):
                    print(f"stopping at the ${meter.max_cost:.2f} limit")
                    break
                batch = jobs[start : start + IN_FLIGHT]
                results = speak_part.starmap([(path.stem, chunk) for path, chunk in batch])
                for (path, _), (heard, seconds) in zip(batch, results, strict=True):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(heard, ensure_ascii=False))
                    meter.add(0, 0, (seconds + START_SECONDS) * PER_SECOND)
                done = min(start + IN_FLIGHT, len(jobs))
                left = (time.time() - started) * (len(jobs) / done - 1) / 60
                print(f"{done} of {len(jobs)} parts, about {left:.0f} min left", flush=True)
    except (modal.exception.AuthError, modal.exception.InvalidError) as error:
        raise modal_errors(error) from error
    print(f"the voices cost about ${meter.cost:.3f}")


def pronounce(words: dict[str, list[str]]) -> dict[str, list[str]]:
    """The phonemes each voice says for each of its words on its own, all in one Modal app, as
    Modal limits how fast apps start."""
    try:
        with app.run():
            return dict(zip(words, pronounce_words.starmap(list(words.items())), strict=True))
    except (modal.exception.AuthError, modal.exception.InvalidError) as error:
        raise modal_errors(error) from error
