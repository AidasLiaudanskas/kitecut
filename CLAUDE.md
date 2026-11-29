# kitecut — guide for coding agents

Read this before changing anything. User-facing documentation is in `README.md` and
`docs/USAGE.md`; this file is about where things live and how to work here.

## What goes where

```
kitecut/
  types.py       THE CONTRACT. Dataclasses, file schemas, every module's entry-point signature,
                 event kinds, default ratings, jump_rating(). Read it first.
  telemetry.py   GoPro GPMF track -> ClipTelemetry (accelerometer, GPS, face). No detection logic.
  events.py      Sensor detectors: impact, air, face, stopped, talking (face + audio speech). Thresholds are constants at the top.
  fit.py         Garmin FIT file recorded with the Surfr watch app -> Jump list (`kitecut jumps`).
  surfr.py       Jump log CSV (read and write) -> events. Decides first person vs third person by camera distance.
  frames.py      1 fps keyframe extraction and contact sheets. Caches under the output folder.
  classify.py    Haiku via the `claude` CLI, one sheet per call, cached per sheet.
  segments.py    Events -> padded, merged segments. labels.csv and segments.json I/O. Fusion rules
                 (ignored Haiku labels, crash confirmation, Haiku talking dropped when a sensor one overlaps, jump label overlays).
  track.py       Finds a distant rider against the sky (OpenCV dark-blob heuristic) for the zoom.
  render.py      ffmpeg cut + concat. Stream copy, re-encode, burned-in labels.
  review.py      Local web server (stdlib, inline HTML/JS). `/` rates events: the only code besides `analyze`
                 that writes labels.csv. `/highlight` picks and orders jumps and talking moments, saves
                 OUT/highlight/pick.json + segments.json, and renders them; it never writes labels.csv.
  cli.py         analyze / cut / review / render / jumps. Orchestration only: no detection or cutting logic here.
  audio.py       Per-second loudness, wind-band energy and Silero VAD speech probability (pysilero-vad, no torch).
tests/           One test file per module. conftest.py builds synthetic ClipTelemetry.
docs/USAGE.md    User guide.
out/             All generated output. Git-ignored.
sessions/        Personal jump logs and Garmin FIT files. Git-ignored. Never commit.
```

Data flows one way:

```
clips -> telemetry + audio -> events ─┐
jump log -> surfr ────────────────────┼-> labels.csv -> segments -> segments.json -> render -> mp4
clips -> frames -> classify ──────────┘        ^ the user edits this file (by hand or with `review`)

FIT files (Surfr watch app) -> fit -> jumps.csv   (`kitecut jumps`; the jump log above is this file)

labels.csv -> review `/highlight` -> highlight/pick.json -> highlight/segments.json -> render -> mp4
```

## Rules

1. **Source footage is read-only.** Never write next to the clips. Everything goes under `--out`.
2. **`types.py` is the contract.** If a change needs a new field or signature, change `types.py`
   first and say so; do not work around it inside one module.
3. **`labels.csv` belongs to the user.** `analyze` may rewrite it and `review` changes
   one rating per key press, on the user's behalf; `cut` and `render` must never modify it.
   **Re-running `analyze` into a folder replaces its labels.csv and loses the user's ratings**: never do
   that to a folder the user has rated; analyze into a scratch `--out` and copy rows across instead. Hand edits win over automatic rules, which is why crash demotion runs in `analyze`
   and not in `cut`.
4. **Do not change `classify.PROMPT` or `FRAME_LABELS` casually.** Both are part of the cache key;
   changing them throws away every cached Haiku result (about 11 minutes per 30 minutes of
   footage). To stop using a label, filter it downstream, as `segments.UNRELIABLE_LABELS` does.
5. **Thresholds are named constants at the top of their module**, each with a one-line reason.
   When you change one, measure before and after on real footage and put the result in the
   commit message.
6. **Measure, do not assume.** Several obvious ideas were wrong here: jumps are not free fall
   (the kite carries the rider, so there is no low-g window), and Haiku cannot see the camera
   carrier's own jumps in 1 fps stills (1 correct of 20).
7. **One heavy job at a time.** 4K HEVC decode and encode saturate a laptop. Develop against short
   clips; run full renders serially.
8. **Tests say why.** Each test's name or comment states the reason the behaviour matters, and it
   must fail if that rule changes. Tests never call `claude` and never decode long footage.

## Where to make common changes

| Change | Where |
|---|---|
| Detector sensitivity | constants at the top of `events.py` |
| Reading Surfr jumps out of FIT files, the `jumps` command | `fit.py` (field layout in its docstring); CSV writing in `surfr.write_jumps`; the command in `cli.py` |
| First/third person distance, rating for filmed jumps | `surfr.py` |
| Height-to-rating scale | `jump_rating` in `types.py` |
| Default padding and merging | defaults in `cli.py`, logic in `segments.build` |
| Which Haiku labels are trusted, crash confirmation | `segments.py` |
| Label text, timing | `segments.py` (overlay building) |
| Label look, font, position, encode settings | constants at the top of `render.py` |
| Zoom on the filmed rider: when it applies, padding | `ZOOM_*` constants in `render.py`; detection in `track.py` |
| Talking-to-camera detection | `SPEECH_*` constants and `talking` in `events.py`; speech probability in `audio.py` |
| Highlight picker: what is a candidate, markers, per-item padding | `review.py` (`_pickable_events`, `candidates`, `_resolve_pick`); page is `HIGHLIGHT_PAGE` |
| A new CLI flag | `cli.py`, passing through to an existing library function |
| A new event kind | `types.py` (kinds, default rating), then the module that emits it |

## Running things

```bash
uv sync
uv run pytest                                   # 2 tests skip without real footage
KITECUT_TEST_CLIPS="/path/to/clips" uv run pytest   # runs the two integration tests
uv run kitecut analyze "/path/to/clips" --out out/dev --no-vision
```

To look at the review pages while developing, run `uv run kitecut review out/dev` (rating page at `/`,
picker at `/highlight`) against a copy of an analysed folder, never the user's own.

The integration tests expect clips named `GX011106.MP4` and `GX011112.MP4` in that folder and skip
otherwise.

## Working with several agents

The modules were built in parallel by separate agents against `types.py`, and that split still
works: sensors (`telemetry`, `events`, `surfr`, `audio`), vision (`frames`, `classify`) and cut
(`segments`, `render`) share no files. `cli.py` depends on all three, so wire it last. Use a small,
cheap model for batch image inspection and keep it away from design decisions; its frame-level
answers were approximate and should be spot-checked.

## Not built yet

- Using `audio.py` loudness and wind features in detection (only `speech` is used, by `events.talking`).
- Verifying Haiku `jump_other` calls with denser frames or a crop.
- A tracker that follows the filmed rider for the whole jump: `track.py` finds them on 20-70% of
  frames and loses them in front of cloud, at the horizon and in sun glare.
- Keeping the user's ratings when `analyze` is run again on the same folder.
- Editing an event's kind or times, or adding an event, from the review page (ratings only today).
