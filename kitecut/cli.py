"""Command-line entry point: orchestration only. All logic lives in the library modules."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from kitecut import audio, classify, events, fit, frames, render, review, segments, surfr, telemetry
from kitecut.types import SEMANTIC_KINDS, SENSOR_KINDS


class CliError(Exception):
    pass


def _add_cut_args(p):
    p.add_argument("--pre", type=float, default=3.0)
    p.add_argument("--post", type=float, default=4.0)
    p.add_argument("--merge-gap", type=float, default=3.0)


def _build_and_report(evs, folder: Path, clips_info: dict, args, segments_path: Path | None = None) -> None:
    durations = {n: c["duration"] for n, c in clips_info.items()}
    utc_starts = {n: c["utc_start"] for n, c in clips_info.items()}
    segs = segments.build(evs, durations, utc_starts, args.pre, args.post, args.merge_gap)
    segments.write_segments_json(segments_path or folder / "segments.json", segs)
    total = sum(durations.values())
    kept = sum(s.end - s.start for s in segs)
    pct = 100 * kept / total if total else 0.0
    print(f"footage {total:.0f} s, kept {kept:.0f} s ({pct:.1f}%), {len(segs)} segments")
    for (kind, source), n in sorted(Counter((e.kind, e.source) for e in evs).items()):
        print(f"  {kind} ({source}): {n}")


def _candidate_sheets(evs, all_frames, out: Path) -> None:
    for e in evs:
        if e.rating <= 0:
            continue
        own = [f for f in all_frames if f.clip == e.clip and e.t0 - 2 <= f.t <= e.t1 + 2]
        if own:  # one subfolder per candidate: contact_sheets names files by clip stem only
            frames.contact_sheets(own, out / f"{Path(e.clip).stem}_{e.t0:06.1f}_{e.kind}")


def analyze(args) -> None:
    src = Path(args.source_dir)
    clips = sorted(p for p in src.iterdir() if p.suffix in (".MP4", ".mp4")) if src.is_dir() else []
    if not clips:
        raise CliError(f"no .MP4 clips found in {src}")
    out = Path(args.out) if args.out else Path("out") / src.resolve().name.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)

    tels, evs = [], []
    for i, path in enumerate(clips, 1):
        tel = telemetry.load(path)
        try:
            aud = audio.features(path)
        except Exception as err:  # no audio track, ffmpeg or VAD failure: carry on without talking events
            print(f"warning: {path.name}: no audio analysis ({type(err).__name__}: {err})", file=sys.stderr)
            aud = None
        found = events.detect(tel, aud)
        tels.append(tel)
        evs += found
        print(f"[{i}/{len(clips)}] {path.name}: {tel.duration:.0f} s, {len(found)} sensor events")
    if args.jumps:
        evs += surfr.to_events(surfr.load_jumps(Path(args.jumps)), tels)

    all_frames = []
    if not args.no_vision:
        sheets = []
        for tel in tels:
            fr = frames.extract(tel.path, out / "frames")
            all_frames += fr
            sheets += frames.contact_sheets(fr, out / "sheets")
        tel_by_clip = {t.clip: t for t in tels}
        labelled = segments.labels_to_events(classify.classify_sheets(sheets, out / "haiku"))
        for e in labelled:
            e.utc = tel_by_clip[e.clip].utc_at(e.t0)
        evs += labelled

    evs = segments.drop_duplicate_talking(segments.demote_unconfirmed_crashes(evs))
    evs.sort(key=lambda e: (e.clip, e.t0))
    segments.write_labels_csv(out / "labels.csv", evs)
    if not args.no_vision:
        _candidate_sheets(evs, all_frames, out / "candidates")
    clips_info = {t.clip: {"duration": t.duration, "utc_start": t.utc_at(0.0)} for t in tels}
    (out / "clips.json").write_text(json.dumps({"source_dir": str(src.resolve()), "clips": clips_info}, indent=2) + "\n")
    _build_and_report(evs, out, clips_info, args)
    print(f"wrote {out}/labels.csv, clips.json, segments.json")


def _read_clips_json(folder: Path) -> dict:
    p = folder / "clips.json"
    if not p.exists():
        raise CliError(f"{p} not found (run `kitecut analyze` first)")
    return json.loads(p.read_text())


def cut(args) -> None:
    labels = Path(args.labels_csv)
    try:
        evs = segments.read_labels_csv(labels)
    except (ValueError, OSError) as err:
        raise CliError(str(err))
    folder = labels.resolve().parent
    info = _read_clips_json(folder)["clips"]
    unknown = sorted({e.clip for e in evs} - set(info))
    if unknown:
        raise CliError(f"{labels}: clip(s) not in clips.json: {', '.join(unknown)}")
    if args.carrier:
        other = segments.other_carrier_clips(evs)  # from all rows, before any filtering
        print(f"clips carried by someone else: {', '.join(sorted(other)) or 'none'}")
        evs = [e for e in evs if (e.clip in other) == (args.carrier == "other")]
    if args.kinds:
        valid = list(dict.fromkeys(SENSOR_KINDS + SEMANTIC_KINDS))
        bad = sorted(set(args.kinds) - set(valid))
        if bad:
            raise CliError(f"unknown kind(s): {', '.join(bad)}; valid kinds: {', '.join(valid)}")
        evs = [e for e in evs if e.kind in args.kinds]
    _build_and_report(evs, folder, info, args, Path(args.output) if args.output else None)


def render_cmd(args) -> None:
    seg_path = Path(args.segments_json).resolve()
    folder = seg_path.parent
    if not (folder / "clips.json").exists() and (folder.parent / "clips.json").exists():
        folder = folder.parent  # the highlight picker saves to OUT/highlight/segments.json
    source_dir = Path(_read_clips_json(folder)["source_dir"])
    segs = segments.read_segments_json(seg_path)
    out = Path(args.output) if args.output else seg_path.parent / "highlight.mp4"
    try:
        result = render.render(segs, source_dir, out, args.min_rating, args.reencode, args.labels, args.preview, args.zoom)
    except (ValueError, FileNotFoundError) as err:
        raise CliError(str(err))
    print(f"{result} ({render.probe_duration(result):.1f} s)")


def jumps_cmd(args) -> None:
    merged = {}  # takeoff time -> Jump: exact duplicate takeoffs (overlapping exports) collapse
    for name in args.fit_files:
        try:
            found, count = fit.read_jumps(Path(name))
        except (ValueError, OSError, ImportError) as err:
            raise CliError(f"{name}: {err}")
        note = f" (warning: the file's own jump count is {count})" if count is not None and count != len(found) else ""
        print(f"{Path(name).name}: {len(found)} jumps{note}")
        for j in found:
            merged.setdefault(j.utc_time, j)
    out = Path(args.output)
    try:
        surfr.write_jumps(out, [merged[k] for k in sorted(merged)])
    except OSError as err:
        raise CliError(f"{out}: {err}")
    print(f"{len(merged)} jumps -> {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kitecut", description="Cut the boring parts out of GoPro kite footage")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="detect events and propose segments")
    a.add_argument("source_dir")
    a.add_argument("--out")
    a.add_argument("--jumps")
    a.add_argument("--no-vision", action="store_true")
    _add_cut_args(a)
    a.set_defaults(func=analyze)

    j = sub.add_parser("jumps", help="turn Garmin FIT files recorded with the Surfr app into a jump log CSV")
    j.add_argument("fit_files", nargs="+", metavar="FIT", help=".fit file or the .zip Garmin Connect exports")
    j.add_argument("-o", "--output", required=True, help="jump log CSV to write")
    j.set_defaults(func=jumps_cmd)

    c = sub.add_parser("cut", help="rebuild segments.json from an edited labels.csv")
    c.add_argument("labels_csv")
    c.add_argument("--kinds", nargs="+", help="keep only events of these kinds (default: all)")
    c.add_argument("--carrier", choices=["wearer", "other"],
                   help="keep only clips carried by the jump-log owner (wearer) or by someone else (default: all)")
    c.add_argument("-o", "--output", help="segments file to write (default: segments.json next to labels.csv)")
    _add_cut_args(c)
    c.set_defaults(func=cut)

    r = sub.add_parser("render", help="render segments.json to one video")
    r.add_argument("segments_json")
    r.add_argument("-o", "--output")
    r.add_argument("--min-rating", type=int, default=1)
    r.add_argument("--reencode", action="store_true")
    r.add_argument("--labels", action="store_true", help="burn jump height/airtime labels into the video (implies --reencode)")
    r.add_argument("--preview", action="store_true", help="fast 1080p review render (implies --reencode)")
    r.add_argument("--zoom", action="store_true", help="2x crop that follows the rider in third-person jumps; "
                   "implies --preview (output is 1080x1920 either way, so zoomed and plain pieces concat)")
    r.set_defaults(func=render_cmd)

    v = sub.add_parser("review", help="rate events in the browser: watch each one, press 0-3")
    v.add_argument("out_dir")
    v.add_argument("--port", type=int, default=8765)
    v.set_defaults(func=lambda args: review.serve(Path(args.out_dir), args.port))

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except CliError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
