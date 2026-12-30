"""Create synthetic audio for the demo and the tests.

Nothing here is a real recording. The "voice" is filtered noise shaped into
syllables and pauses, and the "music" is a set of slowly changing chords.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from narration_check import SAMPLE_RATE


def speech_like(seconds: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = int(seconds * SAMPLE_RATE)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    hertz = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    spectrum *= ((hertz > 120) & (hertz < 4000)) / np.maximum(hertz, 300) ** 0.7
    noise = np.fft.irfft(spectrum, size)

    envelope = np.zeros(size)
    position = int(0.2 * SAMPLE_RATE)
    while position < size:
        for _ in range(rng.integers(6, 14)):
            length = int(rng.uniform(0.12, 0.28) * SAMPLE_RATE)
            end = min(position + length, size)
            if end <= position:
                break
            shape = np.sin(np.linspace(0, np.pi, length)) ** 0.5 * rng.uniform(0.5, 1.0)
            envelope[position:end] = shape[:end - position]
            position = end
        position += int(rng.uniform(0.25, 0.7) * SAMPLE_RATE)

    voice = noise * envelope
    return 0.5 * voice / np.max(np.abs(voice))


def music_like(seconds: float, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = int(seconds * SAMPLE_RATE)
    time = np.arange(size) / SAMPLE_RATE
    music = 0.02 * rng.standard_normal(size)
    for root in (110.0, 130.8, 146.8, 98.0):
        for ratio in (1.0, 1.25, 1.5, 2.0, 3.0):
            swell = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.03, 0.12) * time + rng.uniform(0, 6))
            music += swell * np.sin(2 * np.pi * root * ratio * time + rng.uniform(0, 6)) / ratio
    return 0.5 * music / np.max(np.abs(music))


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(pcm.tobytes())


def broken_mix(voice: np.ndarray, music: np.ndarray) -> np.ndarray:
    """A mix with one cut word, one loud music section and a late ending."""
    rate = SAMPLE_RATE
    damaged = voice.copy()
    damaged[int(4.0 * rate):int(4.3 * rate)] = 0
    late = np.concatenate((damaged[:30 * rate], np.zeros(int(0.12 * rate)), damaged[30 * rate:]))
    level = np.full(music.size, 0.08)
    level[10 * rate:20 * rate] = 1.2
    mix = level * music
    mix[:late.size] += late
    return 0.7 * mix


def main() -> None:
    folder = Path("demo")
    folder.mkdir(exist_ok=True)
    voice, music = speech_like(40), music_like(41)
    write_wav(folder / "narration.wav", voice)
    write_wav(folder / "good_mix.wav", 0.7 * (voice + 0.08 * music[:voice.size]))
    write_wav(folder / "broken_mix.wav", broken_mix(voice, music))
    print(f"Wrote 3 files to {folder}")


if __name__ == "__main__":
    main()
