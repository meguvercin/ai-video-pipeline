import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_demo import music_like, speech_like, write_wav
from narration_check import SAMPLE_RATE as RATE
from narration_check import analyze, main, passed

SECONDS = 40
VOICE = speech_like(SECONDS)
MUSIC = music_like(SECONDS)


def speech_after(second, length=0.3):
    """First moment after `second` where the voice speaks for `length` seconds."""
    step = RATE // 20
    needed = round(length * 20)
    levels = np.abs(VOICE[:VOICE.size // step * step].reshape(-1, step)).mean(axis=1)
    speaking = levels > 0.2 * np.percentile(levels, 95)
    first = int(second * 20)
    return next(i for i in range(first, speaking.size) if speaking[i:i + needed].all()) / 20


def mix(voice=VOICE, music_level=0.08, gain=0.7):
    return gain * (voice + music_level * MUSIC)


class CleanMix(unittest.TestCase):
    def test_quiet_music_passes(self):
        windows = analyze(VOICE, mix())
        self.assertTrue(passed(windows), windows)
        self.assertEqual({window.shift_ms for window in windows}, {0.0})

    def test_level_change_alone_passes(self):
        self.assertTrue(passed(analyze(VOICE, mix(gain=0.1))))

    def test_no_false_alarms_across_many_voices(self):
        for seed in range(20):
            voice, music = speech_like(20, seed), music_like(20, seed + 100)
            windows = analyze(voice, 0.7 * (voice + 0.12 * music))
            self.assertTrue(passed(windows), (seed, windows))


class BrokenMix(unittest.TestCase):
    def test_late_voice_is_measured(self):
        for delay_ms in (-250, -40, 40, 300):
            shifted = np.roll(VOICE, int(delay_ms * RATE / 1000))
            for window in analyze(VOICE, mix(shifted))[1:3]:
                self.assertIn("shifted", window.status)
                self.assertAlmostEqual(window.shift_ms, delay_ms, delta=1)

    def test_small_shift_is_accepted(self):
        shifted = np.roll(VOICE, int(0.010 * RATE))
        self.assertTrue(passed(analyze(VOICE, mix(shifted))))

    def test_loud_music_is_reported_only_where_it_is_loud(self):
        level = np.full(VOICE.size, 0.08)
        level[10 * RATE:20 * RATE] = 1.5
        statuses = [window.status for window in analyze(VOICE, 0.7 * (VOICE + level * MUSIC))]
        self.assertIn("masked", statuses[1])
        self.assertEqual([statuses[0], statuses[2], statuses[3]], ["ok"] * 3)

    def test_cut_word_is_located(self):
        cut = speech_after(22)
        damaged = VOICE.copy()
        damaged[int(cut * RATE):int((cut + 0.3) * RATE)] = 0
        windows = analyze(VOICE, mix(damaged))
        self.assertEqual([window.status for window in windows], ["ok", "ok", "cut", "ok"])
        start, end = windows[2].cuts_s[0]
        self.assertAlmostEqual(start, cut, delta=0.1)
        self.assertAlmostEqual(end, cut + 0.3, delta=0.1)

    def test_missing_voice(self):
        windows = analyze(VOICE, 0.7 * MUSIC)
        self.assertEqual({window.status for window in windows}, {"missing"})

    def test_mix_that_ends_early(self):
        windows = analyze(VOICE, mix()[:20 * RATE])
        self.assertEqual([w.status for w in windows], ["ok", "ok", "missing", "missing"])


class Edges(unittest.TestCase):
    def test_pause_in_narration_is_not_a_problem(self):
        voice = VOICE.copy()
        voice[10 * RATE:20 * RATE] = 0
        windows = analyze(voice, mix(voice))
        self.assertEqual(windows[1].status, "no speech")
        self.assertTrue(passed(windows))

    def test_silent_mix(self):
        self.assertEqual({w.status for w in analyze(VOICE, np.zeros(VOICE.size))}, {"missing"})


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is not installed")
class CommandLine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        write_wav(self.folder / "voice.wav", VOICE)

    def test_video_with_aac_audio_passes(self):
        write_wav(self.folder / "mix.wav", mix())
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=5",
             "-i", self.folder / "mix.wav", "-shortest", "-c:v", "mpeg4", "-c:a", "aac",
             self.folder / "final.mp4"],
            check=True,
        )
        report = self.folder / "report.json"
        code = main([str(self.folder / "voice.wav"), str(self.folder / "final.mp4"), "--json", str(report)])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(report.read_text("utf-8"))["passed"])

    def test_problem_gives_exit_code_1(self):
        write_wav(self.folder / "mix.wav", mix(np.roll(VOICE, RATE // 5)))
        self.assertEqual(main([str(self.folder / "voice.wav"), str(self.folder / "mix.wav")]), 1)

    def test_unreadable_file_gives_exit_code_2(self):
        broken = self.folder / "broken.mp4"
        broken.write_text("not a video", "utf-8")
        self.assertEqual(main([str(self.folder / "voice.wav"), str(broken)]), 2)
        self.assertEqual(main([str(self.folder / "voice.wav"), str(self.folder / "none.mp4")]), 2)


if __name__ == "__main__":
    unittest.main()
