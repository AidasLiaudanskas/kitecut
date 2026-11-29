# Using kitecut

A walk through one session, from a folder of GoPro clips to finished videos.

## 1. Before you start

- Record with GPS on. kitecut reads the GoPro's own telemetry track; without a GPS fix it cannot
  find jumps or line up a jump log.
- Put the clips of one trip in one folder. Clips from several days can share a folder.
- Optional: a jump log CSV (see [Jump log](#jump-log)).
- Optional: the `claude` CLI, logged in, for the Haiku step.

```bash
uv sync
```

## 2. Analyze

If you have a Surfr watch recording, make the jump log first (see [Jump log](#jump-log)):
`uv run kitecut jumps activity.fit.zip -o jumps.csv`.

```bash
uv run kitecut analyze "/path/to/clips" --out out/trip --jumps jumps.csv
```

| Flag | Meaning |
|---|---|
| `--out DIR` | Where everything is written. Default: `out/<clips folder name>`. |
| `--jumps FILE` | Jump log CSV. Without it, jumps come from GoPro GPS only. |
| `--no-vision` | Skip frame extraction and Haiku. Sensors and jump log only; takes seconds. |
| `--pre`, `--post` | Seconds kept before and after each event. Default 3 and 4. |
| `--merge-gap` | Segments closer than this are joined. Default 3. |

How long it takes: telemetry is a few seconds per clip, and the audio step under a second per minute
of footage. Frame extraction is about 1 minute per
30 minutes of 4K footage. Haiku was about 11 minutes for 30 minutes of footage (306 calls, four at
a time). Every Haiku result is cached, so an interrupted run resumes and a second run takes
seconds.

**Running `analyze` again into the same folder writes a fresh `labels.csv`: ratings and hand edits in the
old one are lost.** Copy the file first, or analyze into a new `--out` folder.

### What lands in the output folder

| Path | What it is | Edit it? |
|---|---|---|
| `labels.csv` | One row per detected event. The source of truth for cuts. | Yes |
| `segments.json` | The cut list built from `labels.csv`. | Possible, but `cut` overwrites it |
| `clips.json` | Clip durations, UTC start times, and the source folder. | No |
| `candidates/<clip>_<time>_<kind>/` | A contact sheet per event, for reviewing. | No |
| `sheets/` | The 1 fps contact sheets Haiku saw. | No |
| `frames/`, `haiku/` | Caches. Delete to force a redo. | No |

## 3. Review and rate (optional)

The quick way is the review page:

```bash
uv run kitecut review out/trip
```

Open the printed address (it only listens on your own machine). Each event plays on a loop from
3 s before to 4 s after. Press `0`-`3` to rate it and move on; `j`/`k` or the arrow keys step
without rating, space pauses, `r` replays. The chips at the top choose which kinds are listed.
Every key press is saved to `labels.csv` straight away. The page plays the original clips, so it
needs a browser that decodes HEVC (Safari does; Chrome does on Apple silicon).

### Highlight picker

The review server has a second page, `http://127.0.0.1:8765/highlight`, linked from the rating page
(and back). It lists every measured jump (a Surfr jump with a height and airtime, rating above 0) and every
talking-to-camera moment rated above 0, as a card with its contact sheet, height and airtime (jumps) or
length (talking), first or third person, clip, time and rating. Clips filmed from a friend's camera say
"friend's camera". Sort by height, airtime, length, rating or time; filter first, third or talking. The three highest jumps by
height and by airtime carry a badge.

Click a card to play that jump on a loop, from the "before" seconds ahead of takeoff to the "after"
seconds past landing (default 2.0 and 1.5 s). The before/after boxes above the list are defaults; each chosen
item has its own before/after boxes (highlighted once set, with a reset) for a jump that needs more run-up or tail. Add puts it in the highlight. The right-hand list is the
running order: drag items, or use the arrow buttons, or Alt+up/down on a focused item. It shows each
item's length and the total against the target (default 60 s). "Start from top" fills it with the N
highest jumps.

A first-person jump with talking or a face in the 20 s after landing shows a "talking +8 s" or "face +5 s"
pill (offset from landing); the "talk after" filter lists only those. In the chosen list, "+talk" sets that
item's own "after" to cover the comment (up to 30 s), so jump and comment are one clip.

Every change is saved at once to `highlight/pick.json` and `highlight/segments.json` in the output
folder (one segment per jump, in your order, with its label). A jump that is no longer in
`labels.csv` is dropped, with a note. The page never writes `labels.csv`.

"Render highlight" renders the saved list with labels and zoom to `highlight/highlight.mp4`, one
render at a time, takes about as long as the video, and plays the result when done. Reloading the page
does not stop a render. The same file can be rendered by hand:
`kitecut render out/trip/highlight/segments.json --labels --zoom`.

Or open `labels.csv` in a spreadsheet or text editor.

| Column | Meaning |
|---|---|
| `clip`, `t0`, `t1` | Which clip, and the event's start and end in seconds |
| `kind` | See the table below |
| `rating` | 0 = drop, 1 = ok, 2 = good, 3 = best. The only column you normally change. |
| `source` | `sensor`, `surfr`, `haiku`, or `user` for rows you add |
| `utc` | GPS time of `t0` |
| `note` | Details. For jumps it holds the height and airtime that get burned into the video. |

| Kind | Found by | Default rating |
|---|---|---|
| `jump_self` | Jump log, camera within 15 m of the watch | 1 under 3 m, 2 under 6 m, 3 above |
| `jump_other` | Jump log with camera farther away, or Haiku | 1 (log) or 2 (Haiku) |
| `air` | GoPro GPS altitude bump | by height, same scale |
| `impact` | Accelerometer above 4 g | 1 |
| `face` | GoPro face detection, or Haiku | 1 |
| `talking_to_camera` | Speech in the audio next to a GoPro face run (Silero VAD), or Haiku. A Haiku one that overlaps an audio one is not listed twice. | 2 |
| `crash` | Haiku, kept only with an impact within 2 s | 2, otherwise 0 |
| `stopped` | GPS speed under 1.5 m/s | 0 (context only) |

To add something kitecut missed, add a row with the clip name, times, a kind, a rating and
`user` as the source. To change the numbers shown on a jump, edit its `note`, keeping the form
`height 7.4 m airtime 6.0 s`.

Then rebuild the cut list:

```bash
uv run kitecut cut out/trip/labels.csv
```

| Flag | Meaning |
|---|---|
| `--kinds KIND ...` | Build the cut from these kinds only. |
| `--carrier wearer\|other` | Keep only clips carried by the jump log's owner (`wearer`) or by someone else (`other`). A clip counts as someone else's when the jump log has only far-away jumps in it and no near one; a clip with no logged jumps counts as the wearer's. Applied before `--kinds`. |
| `-o FILE` | Write to another segments file instead of `segments.json`. |
| `--pre`, `--post`, `--merge-gap` | As for `analyze`. |

`cut` never calls ffmpeg or Haiku. It is instant, so iterate freely.

## 4. Render

```bash
uv run kitecut render out/trip/segments.json --min-rating 2
```

| Flag | Meaning |
|---|---|
| `-o FILE` | Output video. Default: `highlight.mp4` next to the segments file. |
| `--min-rating N` | Keep segments rated N or higher. Default 1. |
| `--reencode` | Frame-exact cuts. About realtime on Apple silicon. |
| `--labels` | Burn each jump's height and airtime into the picture. Implies `--reencode`. |
| `--preview` | Fast review render: short side scaled to 1080 px (portrait 1080x1920), 12 Mbps. Implies `--reencode`; combines with `--labels`. |
| `--zoom` | In third-person shots with a logged jump, follow the rider with a 2x crop (1080x1920 cut from the 2160x3840 frame, no upscaling) while the tracker has them, and show the full picture before and after. Implies `--preview`. Shots without a logged jump, or with fewer than 15 detections around it, are not zoomed. One line per segment says what happened. |

Without `--reencode` the video is stream-copied: lossless and finished in seconds, but each
segment starts up to 1 second early because cuts can only begin on a keyframe.

Labels: a jump from the log shows `7.4 m  6.0 s`. A jump found only by GoPro GPS shows `~6.3 m`,
because that height is an estimate and airtime is not measured.

## Recipes

**Biggest jumps only, labelled**

```bash
uv run kitecut render out/trip/segments.json --min-rating 3 --labels -o out/trip/best.mp4
```

**First-person and third-person as separate videos**

```bash
uv run kitecut cut out/trip/labels.csv --carrier wearer --kinds jump_self air impact face talking_to_camera crash -o out/trip/segments_first_person.json
uv run kitecut cut out/trip/labels.csv --carrier other --kinds jump_self air impact face talking_to_camera crash -o out/trip/segments_friend_first_person.json
uv run kitecut cut out/trip/labels.csv --kinds jump_other -o out/trip/segments_third_person.json
uv run kitecut render out/trip/segments_third_person.json --labels -o out/trip/third_person.mp4
```

**No jump log, no Claude**

```bash
uv run kitecut analyze "/path/to/clips" --out out/trip --no-vision
uv run kitecut render out/trip/segments.json --min-rating 2 --labels
```

## Jump log

A CSV whose first three columns are:

```
utc_time,height_m,airtime_s
2026-11-28T17:24:13Z,6.2,5.8
```

- `utc_time` is the takeoff moment, ISO 8601, UTC.
- Optional `takeoff_lat` and `takeoff_lon` columns let kitecut tell whether the camera was on the
  person who jumped. Without them every logged jump counts as the camera carrier's.
- Other columns are ignored.

### Making it from the watch

`kitecut jumps` converts Garmin FIT activity files recorded with the Surfr watch app:

```bash
uv run kitecut jumps session1.fit.zip session2.fit.zip -o jumps.csv
```

Get the file by exporting the activity's original file from Garmin Connect (it arrives as a `.zip`;
kitecut reads the `.zip` or the `.fit` as is). It only works for activities recorded with Surfr
running on the watch, since the jumps are the app's own data; an ordinary Garmin activity is
refused. Several files are merged into one list sorted by takeoff time, and a jump that appears in
two files counts once. The command prints one line per file and warns when the number of jumps it
found differs from the jump count the app stored in that file.

The position written for each jump is the watch wearer's. `kitecut analyze` compares it with the
camera's GPS: within 15 m the jump is first person (the camera carrier), farther away it is a jump
being filmed (third person), so wear the watch on the person who jumps.

## Known limits

- `--zoom` follows the filmed rider only while the tracker can see them against open sky. The
  shot cuts to the 2x crop for that span and back to the full picture outside it. At 2x a rider
  40 m away is still small (about 100 px tall in a 1920 px picture), and the tracker sometimes
  locks onto the rider's kite or loses them in front of cloud.
- Tested on one camera model (HERO13 Black) and three days of footage.
- Jumps under about 2 m are not detected from GPS.
- A jump in the first or last 10 seconds of a clip is measured against a one-sided baseline and
  its height can be off.
- Haiku sees one frame per second at reduced size. A rider far from the camera is a few pixels
  tall; expect misses and false alarms in `jump_other`.
- Burned-in labels need the font at `/System/Library/Fonts/Supplemental/Arial Bold.ttf` (macOS).
- The re-encode bitrate (60 Mbps HEVC) is a starting value, not tuned.
