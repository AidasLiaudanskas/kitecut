# kitecut 🪁

Cut the boring parts out of GoPro kitesurfing footage and label the jumps.

Point it at a folder of GoPro clips. It finds jumps, faces, talking-to-camera moments and other
riders in the air, writes an editable cut list, and renders a highlight video, optionally with each
jump's height and airtime burned in.

- [docs/USAGE.md](docs/USAGE.md): full walkthrough, every flag, `labels.csv` columns, recipes
- [CLAUDE.md](CLAUDE.md): code layout and working rules, for people and coding agents

## How it finds things

| Signal | Source | Finds |
|---|---|---|
| GPS altitude bumps | GoPro telemetry track (GPMF) | the camera carrier's jumps, height estimate |
| Accelerometer spikes | GoPro telemetry track | hard landings, crashes |
| Face detection | GoPro telemetry track | selfie moments |
| Speech next to a face (Silero VAD) | audio track plus face detection | talking to camera, with real start and end (finds only part of them: wind hides the voice) |
| Jump log (optional) | Surfr app on a Garmin watch, as CSV | measured height and airtime of the watch wearer's jumps |
| Frame classification (optional) | Claude Haiku on 1 fps contact sheets | other riders airborne, talking to camera, crashes |

The camera and the watch do not have to be on the same person. A logged jump within 15 m of the
camera is the carrier's own jump (first person); farther away it is treated as a jump being filmed
(third person). Both clocks are GPS time, so no manual sync is needed.

## Requirements

- macOS, [uv](https://docs.astral.sh/uv/), `ffmpeg` and `ffprobe` on the PATH
- GoPro clips recorded with GPS on (tested with a HERO13 Black)
- Optional: the `claude` CLI, logged in, for the Haiku step. `--no-vision` skips it.

```bash
uv sync
uv run pytest
```

## Usage

```bash
# 0. Optional: jump log from the watch (Garmin FIT files recorded with the Surfr app)
uv run kitecut jumps session1.fit.zip session2.fit.zip -o jumps.csv

# 1. Analyze: writes labels.csv, clips.json, segments.json and review sheets into out/session/
uv run kitecut analyze "/path/to/clips" --out out/session --jumps jumps.csv

# 2. Optional: rate events (0 = drop, 1 = ok, 2 = good, 3 = best) in the browser, or edit
#    out/session/labels.csv by hand, then rebuild
uv run kitecut review out/session
uv run kitecut cut out/session/labels.csv
#    (running analyze again on the same folder resets labels.csv and your ratings)

# 3. Render. Stream copy is near-instant; cuts start up to 1 s early (keyframe snap).
uv run kitecut render out/session/segments.json --min-rating 2

# Burn height and airtime into the picture (re-encodes, about realtime on Apple silicon)
uv run kitecut render out/session/segments.json --min-rating 3 --labels
```

The review server also has a highlight picker at `/highlight`: every measured jump as a card, sorted
by height or airtime; add the ones you want, drag them into order, and render from the page.

Separate first-person and third-person videos. `--carrier wearer` drops clips where a friend held the
camera (the jump log has only far-away jumps there); `--carrier other` keeps only those, for the friend's
own first-person video. A clip with no logged jumps counts as the wearer's.

```bash
uv run kitecut cut out/session/labels.csv --carrier wearer --kinds jump_self air impact face talking_to_camera crash -o out/session/segments_first_person.json
uv run kitecut cut out/session/labels.csv --carrier other --kinds jump_self air impact face talking_to_camera crash -o out/session/segments_friend_first_person.json
uv run kitecut cut out/session/labels.csv --kinds jump_other -o out/session/segments_third_person.json
uv run kitecut render out/session/segments_third_person.json --labels -o out/session/third_person.mp4
```

Without `--jumps`, jumps come from the GoPro's GPS alone: heights are estimates (shown as `~6.3 m`)
and there is no airtime.

## Jump log format

`--jumps` takes a CSV whose first three columns are `utc_time,height_m,airtime_s`, with `utc_time`
the takeoff moment in ISO 8601 UTC. Optional `takeoff_lat` and `takeoff_lon` columns enable the
first-person / third-person split. Extra columns are ignored.

`kitecut jumps` writes this file from Garmin FIT activity files recorded with the Surfr watch app
(`.fit`, or the `.zip` Garmin Connect exports). You can also write the three columns by hand.

## What to expect

Measured on 30 minutes of footage against 38 logged jumps:

- GPS altitude found 20 of 21 first-person jumps with no false alarms (the miss was a 2.2 m hop).
- Haiku cannot tell that the camera carrier is jumping from 1 fps stills (1 correct out of 20), so
  that label is ignored. Its "other rider airborne" calls are useful but unverified; review them.
- A Haiku "crash" is kept only when the accelerometer registered a hit within 2 s.

Source footage is only ever read. Everything is written under the `--out` folder.
