"""Check that an approved narration survived the final mix.

The approved voice track is compared with the audio of the finished video.
Four things are reported: speech that moved, speech that music covers,
short pieces of speech that were cut, and speech that is not there at all.

Usage:
    python narration_check.py narration.wav final.mp4 [--json report.json]

Exit code 0 means the mix passed, 1 means problems were found and 2 means
a file could not be read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Settings:
    window_s: float = 10.0
    max_shift_s: float = 1.0
    shift_tolerance_ms: float = 20.0
    min_voice_ratio_db: float = 6.0
    min_match: float = 0.1
    frame_ms: float = 50.0
    min_cut_ms: float = 100.0
    min_speech_s: float = 0.5
    speech_floor_db: float = -30.0


@dataclass
class Window:
    start_s: float
    end_s: float
    status: str
    match: float | None = None
    shift_ms: float | None = None
    voice_ratio_db: float | None = None
    cuts_s: list[tuple[float, float]] = field(default_factory=list)


class AudioError(RuntimeError):
    """The audio could not be decoded."""


def decode(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode the first audio stream of any audio or video file to mono."""
    if not path.is_file():
        raise AudioError(f"File not found: {path}")
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True, check=False)
    except FileNotFoundError as error:
        raise AudioError("FFmpeg is not installed or not on PATH") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise AudioError(f"FFmpeg could not read {path.name}: {message}")
    samples = np.frombuffer(result.stdout, dtype="<f4").astype(np.float64)
    if samples.size == 0:
        raise AudioError(f"No audio in {path.name}")
    return samples


def _slice(signal: np.ndarray, start: int, length: int) -> np.ndarray:
    """Return signal[start:start + length], with silence outside the signal."""
    out = np.zeros(length)
    first, last = max(start, 0), min(start + length, signal.size)
    if last > first:
        out[first - start:last - start] = signal[first:last]
    return out


def _find_shift(voice: np.ndarray, region: np.ndarray) -> tuple[int, float]:
    """Find where voice fits best in a longer region.

    Returns the offset in samples and the strength of the match from 0 to 1.
    """
    size = 1 << (region.size + voice.size - 1).bit_length()
    spectrum = np.fft.rfft(region, size) * np.conj(np.fft.rfft(voice, size))
    offsets = region.size - voice.size + 1
    products = np.fft.irfft(spectrum, size)[:offsets]

    running = np.concatenate(([0.0], np.cumsum(region**2)))
    energy = np.maximum(running[voice.size:] - running[:-voice.size], 0.0)
    scale = np.sqrt(energy * np.dot(voice, voice))
    floor = 1e-9 * max(float(scale.max()), 1e-12)
    match = np.where(scale > floor, np.abs(products) / np.maximum(scale, floor), 0.0)

    best = int(np.argmax(match))
    return best, float(match[best])


def _find_cuts(
    voice: np.ndarray, mix: np.ndarray, speech: np.ndarray, gain: float, settings: Settings
) -> list[tuple[int, int]]:
    """Find runs of frames where the voice is much weaker than around them.

    A quiet syllable under loud music cannot be judged reliably, so a frame
    only counts when the drop is clearly larger than the estimation error.
    """
    frame = voice.shape[1]
    voice_energy = np.maximum(np.sum(voice**2, axis=1), 1e-20)
    local_gain = np.sum(voice * mix, axis=1) / voice_energy
    background = mix - local_gain[:, None] * voice
    noise = np.sqrt(np.sum(background**2, axis=1) / voice_energy) / abs(gain)
    error = noise / np.sqrt(frame / 8)
    lost = speech & (local_gain / gain + 3 * error < 0.5)

    needed = max(1, round(settings.min_cut_ms / settings.frame_ms))
    cuts, run = [], []
    for index in np.flatnonzero(lost):
        if run and index - run[-1] > 2:
            cuts.append(run)
            run = []
        run.append(int(index))
    if run:
        cuts.append(run)
    return [(run[0], run[-1] + 1) for run in cuts if len(run) >= needed]


def analyze(
    narration: np.ndarray,
    mix: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    settings: Settings = Settings(),
) -> list[Window]:
    """Compare the narration with the mix, one window at a time."""
    frame = int(sample_rate * settings.frame_ms / 1000)
    frames_per_window = max(1, round(settings.window_s * 1000 / settings.frame_ms))
    length = frame * frames_per_window
    margin = int(sample_rate * settings.max_shift_s)

    total = -(-narration.size // length)
    padded = _slice(narration, 0, total * length).reshape(-1, frame)
    levels = np.sqrt(np.mean(padded**2, axis=1))
    loud = float(np.percentile(levels[levels > 0], 95)) if np.any(levels > 0) else 0.0
    is_speech = levels > max(loud * 10 ** (settings.speech_floor_db / 20), 1e-6)

    windows = []
    for number in range(total):
        start = number * length
        span = (start / sample_rate, min(start + length, narration.size) / sample_rate)
        frames = slice(number * frames_per_window, (number + 1) * frames_per_window)
        voice, speech = padded[frames], is_speech[frames]

        if speech.sum() * settings.frame_ms / 1000 < settings.min_speech_s:
            windows.append(Window(*span, status="no speech"))
            continue

        region = _slice(mix, start - margin, length + 2 * margin)
        offset, match = _find_shift(voice.ravel(), region)
        if match < settings.min_match:
            windows.append(Window(*span, status="missing", match=round(match, 3)))
            continue

        aligned = region[offset:offset + length].reshape(-1, frame)
        spoken, heard = voice[speech], aligned[speech]
        gain = float(np.sum(spoken * heard) / np.sum(spoken**2))
        if gain == 0:
            windows.append(Window(*span, status="missing", match=round(match, 3)))
            continue
        background = max(float(np.sum((heard - gain * spoken) ** 2)), 1e-20)
        ratio = 10 * np.log10(gain**2 * float(np.sum(spoken**2)) / background)
        shift_ms = (offset - margin) * 1000 / sample_rate

        cuts = [
            (round((start + a * frame) / sample_rate, 2), round((start + b * frame) / sample_rate, 2))
            for a, b in _find_cuts(voice, aligned, speech, gain, settings)
        ]
        problems = []
        if abs(shift_ms) > settings.shift_tolerance_ms:
            problems.append("shifted")
        if ratio < settings.min_voice_ratio_db:
            problems.append("masked")
        if cuts:
            problems.append("cut")
        windows.append(
            Window(
                *span,
                status=", ".join(problems) or "ok",
                match=round(match, 3),
                shift_ms=round(shift_ms, 1),
                voice_ratio_db=round(float(ratio), 1),
                cuts_s=cuts,
            )
        )
    return windows


def passed(windows: list[Window]) -> bool:
    return all(window.status in ("ok", "no speech") for window in windows)


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def format_report(windows: list[Window]) -> str:
    lines = [f"{'from':>7}  {'to':>7}  {'shift':>8}  {'voice/bg':>8}  status"]
    for window in windows:
        shift = "-" if window.shift_ms is None else f"{window.shift_ms:+.0f} ms"
        ratio = "-" if window.voice_ratio_db is None else f"{window.voice_ratio_db:.1f} dB"
        cuts = "".join(f" [{_clock(a)}-{_clock(b)}]" for a, b in window.cuts_s)
        lines.append(
            f"{_clock(window.start_s):>7}  {_clock(window.end_s):>7}  "
            f"{shift:>8}  {ratio:>8}  {window.status}{cuts}"
        )
    bad = sum(window.status not in ("ok", "no speech") for window in windows)
    lines.append("PASS" if bad == 0 else f"FAIL: {bad} of {len(windows)} windows need a listen")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a narration against the final mix.")
    parser.add_argument("narration", type=Path, help="approved voice track, without music")
    parser.add_argument("final", type=Path, help="finished video or audio mix")
    parser.add_argument("--json", type=Path, help="also write the result to this file")
    parser.add_argument("--min-voice-ratio", type=float, default=Settings.min_voice_ratio_db,
                        metavar="DB", help="lowest accepted voice level over the background")
    parser.add_argument("--shift-tolerance", type=float, default=Settings.shift_tolerance_ms,
                        metavar="MS", help="largest accepted shift")
    args = parser.parse_args(argv)
    settings = Settings(min_voice_ratio_db=args.min_voice_ratio,
                        shift_tolerance_ms=args.shift_tolerance)
    try:
        windows = analyze(decode(args.narration), decode(args.final), settings=settings)
    except AudioError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(format_report(windows))
    if args.json:
        result = {"passed": passed(windows), "windows": [asdict(window) for window in windows]}
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if passed(windows) else 1


if __name__ == "__main__":
    sys.exit(main())
