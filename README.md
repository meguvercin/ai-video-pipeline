# AI video pipeline

How I turn a researched script into a finished, narrated video with AI tools, and how I check the result before it goes out.

I run several narrated video channels on a shared set of tools. The production pipeline is private. This repository describes how it works and includes one small tool, written for this page, that shows the kind of check I rely on. I am happy to walk through the real project on a call.

## The problem

AI tools can produce a voice track, a scene or an edit in minutes. They can also break something that was fine in the previous version. In a long video those mistakes are easy to miss: a word loses its last syllable, the music covers a sentence, or the voice slips out of sync after a late change.

Watching the whole video again after every small edit does not scale. So the pipeline measures what can be measured, and I spend my time on what needs a person.

## How it works

```mermaid
flowchart LR
    A[Research and sources] --> B[Script]
    B --> C[Voice]
    C --> D[Visuals]
    D --> E[Edit and mix]
    E --> F{Automatic checks}
    F -- problem found --> E
    F -- passed --> G{My review}
    G -- changes --> E
    G -- approved --> H[Final render]
```

1. **Research.** Claims are collected with their sources before the script is written.
2. **Script.** The text is settled before any voice is generated, because every later step depends on its timing.
3. **Voice.** The narration is generated, transcribed again and compared with the script.
4. **Visuals.** Archive material, 3D scenes from Blender and graphics drawn in code.
5. **Edit and mix.** Python scripts drive FFmpeg to join picture, voice, music and subtitles.
6. **Automatic checks.** The exported file is checked for voice timing, loudness, and black or frozen frames.
7. **Review.** I watch the cut and either approve it or send it back.
8. **Final render.** The 4K version is made only from an approved cut.

## A problem worth describing

Some cuts were placed using the word timings from a speech-to-text model. Those timings are estimates, and in one video a cut removed the end of one word and the start of the next. The sentence no longer made sense.

The fix had three parts: place cuts in measured silence instead of at word timings, add a very short fade on both sides, and transcribe the edited section again. The tool below looks for the same kind of damage from the other direction. It compares the finished mix with the approved voice.

## The tool: `narration_check.py`

It takes the approved voice track and the finished video, and reports:

| Status | Meaning |
|---|---|
| `shifted` | The voice is there but earlier or later than approved |
| `masked` | Music or effects are too loud against the voice |
| `cut` | A short piece of speech is gone, with its position |
| `missing` | The voice was not found in this part |

### Setup

You need Python 3 and [FFmpeg](https://ffmpeg.org/) on your PATH. There are no API keys and no accounts.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

### Try it

`make_demo.py` creates synthetic audio, so there are no real recordings in this repository. The broken mix has one cut word, ten seconds of loud music and a voice that comes in late after 30 seconds.

```
python make_demo.py
python narration_check.py demo/narration.wav demo/broken_mix.wav
```

```
   from       to     shift  voice/bg  status
00:00.0  00:10.0     +0 ms   12.0 dB  cut [00:04.0-00:04.3]
00:10.0  00:20.0     +0 ms   -6.0 dB  masked
00:20.0  00:30.0     +0 ms   18.0 dB  ok
00:30.0  00:40.0   +120 ms   18.2 dB  shifted
FAIL: 3 of 4 windows need a listen
```

The exit code is 0 for a pass, 1 for problems and 2 for an unreadable file, so a build script can stop on it. Add `--json report.json` to keep the result.

### Tests

```
python -m unittest discover -s tests
```

The tests create damage on purpose and check that it is found in the right place. They also check that clean mixes pass.

### How it decides

The audio is split into ten-second windows. For each one the tool:

1. finds the offset where the approved voice fits best, using cross-correlation
2. subtracts the fitted voice, which leaves music and effects, and compares the two levels while someone is speaking
3. looks for short stretches where the voice is much weaker than in the rest of the window

A quiet syllable under loud music cannot be judged reliably. In that case the tool stays silent about a possible cut instead of guessing.

## Decisions and reasons

| Decision | Reason |
|---|---|
| Check the exported file, not the project | Encoding and muxing can add their own mistakes |
| Keep approved versions untouched and put each revision in a new folder | Every new version can be compared with the last good one |
| Use an exit code instead of a quality score | A script can act on pass or fail; a score still needs someone to interpret it |
| Render 4K last | Long renders are not wasted on cuts that will change |
| Use FFT-based correlation in the tool | It tests every possible offset in a window quickly |

## Built with

Python, NumPy, FFmpeg and Blender, plus speech-to-text and text-to-speech models.

## My role

I work on this alone. I choose the topics, set the direction, watch every version and decide what is good enough to publish. A finished video takes me at least 30 hours of hands-on work.

Mistakes from earlier videos became the checklists and rules the pipeline follows.

## How AI is used, and how I check it

AI coding agents write most of the production scripts. Codex coordinates the work, and Claude is used for second opinions and for some scenes. The tool in this repository was written with Claude Code for this page.

- One agent is in charge. A second model can advise, but its suggestions are tested before they are used.
- Facts need a source. A model's answer is not a source.
- Generated speech is transcribed and compared with the script.
- Finished files are measured, then I watch them.
- Spending credits and publishing need my approval.

## Limitations

- The checks cannot tell whether a story is good, a fact is right or a scene looks natural.
- `narration_check.py` needs the clean voice track. It does not work on a finished video alone.
- It expects the voice at its original speed. Stretched or heavily processed speech may be reported as missing.
- The voice level is an average over each window, so one covered word in a clear section can pass.
- The tests use synthetic audio. The tool was also run on one private 27-minute mix, which passed.
- It was tested on Windows with Python 3.12, NumPy 2.6 and FFmpeg 9.1.
