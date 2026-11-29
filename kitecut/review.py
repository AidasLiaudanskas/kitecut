"""Local review page: watch each event, press 0-3 to rate it. Writes labels.csv in place.

Also serves the highlight picker at /highlight (pick jumps, order them, render).
Serves 127.0.0.1 only. The source clips are streamed read-only and only by names listed in
clips.json. Run: python -m kitecut.review OUT_DIR [--port N]
"""

import argparse
import json
import os
import contextlib
import re
import tempfile
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from kitecut import segments

CHUNK = 1 << 20
HIGHLIGHT_DIR = "highlight"
JUMP_KINDS = ("jump_self", "jump_other")
TALKING_KIND = "talking_to_camera"
DEFAULT_PRE, DEFAULT_POST, DEFAULT_TARGET = 2.0, 1.5, 60.0  # the hand-built highlight used 2 s before, 1.5 s after
MAX_PAD_S, MAX_TARGET_S, MAX_PICK = 30.0, 3600.0, 200  # sanity limits on what a POST may ask for
TALK_AFTER_LANDING_S = 20.0  # the user comments to the camera right after landing; a comment starting later is a different scene
THUMB_T0_TOLERANCE = 0.06  # candidates/ folder names round t0 to 0.1 s, labels.csv to 0.01 s


class ReviewError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def load_clips(out_dir: Path) -> tuple[Path, dict]:
    d = json.loads((out_dir / "clips.json").read_text())
    return Path(d["source_dir"]), d["clips"]


def list_events(out_dir: Path) -> dict:
    _, clips = load_clips(out_dir)
    evs = [{"index": i, **asdict(e)} for i, e in enumerate(segments.read_labels_csv(out_dir / "labels.csv"))]
    for e in evs:
        e["duration"] = clips.get(e["clip"], {}).get("duration")
    return {"events": evs}


def rate(out_dir: Path, body: dict) -> dict:
    """Set one row's rating. Re-reads labels.csv first so hand edits made meanwhile survive,
    and refuses when the row at `index` is no longer the one the page showed."""
    try:
        index, rating = body["index"], body["rating"]
        clip, t0, kind = body["clip"], float(body["t0"]), body["kind"]
    except (KeyError, TypeError, ValueError):
        raise ReviewError("need index, rating, clip, t0, kind")
    if not isinstance(rating, int) or isinstance(rating, bool) or not 0 <= rating <= 3:
        raise ReviewError("rating must be 0, 1, 2 or 3")
    path = out_dir / "labels.csv"
    evs = segments.read_labels_csv(path)
    if not isinstance(index, int) or not 0 <= index < len(evs):
        raise ReviewError("row index out of range; reload the page", 409)
    e = evs[index]
    if (e.clip, e.kind) != (clip, kind) or abs(e.t0 - t0) > 0.005:
        raise ReviewError("labels.csv changed: that row is no longer the same event; reload the page", 409)
    e.rating = rating
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".labels-", suffix=".csv")
    os.close(fd)
    try:
        segments.write_labels_csv(Path(tmp), evs)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return {"index": index, "rating": rating}

def _pickable_events(out_dir: Path) -> list:
    """Events a highlight can use: Surfr jumps with a measured note (numbers go on screen), rating > 0, plus
    every talking_to_camera event with rating > 0 from any source (no numbers, so no overlay)."""
    return [e for e in segments.read_labels_csv(out_dir / "labels.csv") if e.rating > 0 and (
            e.kind == TALKING_KIND
            or (e.source == "surfr" and e.kind in JUMP_KINDS and segments.JUMP_NOTE_RE.search(e.note)))]


def _find_thumb(root: Path, dirs: list[str], clip: str, t0: float, kind: str) -> str | None:
    """'<folder>/<first sheet>' of the candidates/ folder for this event, matched by clip stem, t0 and kind."""
    prefix, suffix = f"{Path(clip).stem}_", f"_{kind}"
    for name in dirs:
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        try:
            if abs(float(name[len(prefix):-len(suffix)]) - t0) > THUMB_T0_TOLERANCE:
                continue
        except ValueError:
            continue
        sheets = sorted(p.name for p in (root / name).glob("*.jpg"))
        if sheets:
            return f"{name}/{sheets[0]}"
    return None


def _talk_after(e, events: list) -> dict | None:
    """A first-person jump's follow-up comment: talking_to_camera or face rows (rating > 0, any source) in the same
    clip that end at or after the landing and start within TALK_AFTER_LANDING_S of it. Offsets are seconds from landing."""
    if e.kind != "jump_self":
        return None  # after a filmed jump a face is the camera holder, not the jumper
    near = [x for x in events if x.clip == e.clip and x.kind in (TALKING_KIND, "face") and x.rating > 0
            and x.t1 >= e.t1 and x.t0 <= e.t1 + TALK_AFTER_LANDING_S]
    if not near:
        return None
    return {"kind": "talking" if any(x.kind == TALKING_KIND for x in near) else "face",
            "start": round(max(0.0, min(x.t0 for x in near) - e.t1), 1),
            "end": round(max(x.t1 for x in near) - e.t1, 1)}


def candidates(out_dir: Path) -> list[dict]:
    _, clips = load_clips(out_dir)
    root = out_dir / "candidates"
    dirs = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    events = segments.read_labels_csv(out_dir / "labels.csv")
    other = segments.other_carrier_clips(events)
    out = []
    for e in _pickable_events(out_dir):
        m = segments.JUMP_NOTE_RE.search(e.note)
        talking = e.kind == TALKING_KIND
        out.append({"clip": e.clip, "t0": e.t0, "t1": e.t1, "kind": e.kind, "length": round(e.t1 - e.t0, 2),
                    "person": "talking" if talking else "first" if e.kind == "jump_self" else "third",
                    "carrier": "other" if e.clip in other else "wearer",
                    "height": None if talking else float(m[1]), "airtime": None if talking else float(m[2]),
                    "utc": e.utc, "rating": e.rating, "talk_after": None if talking else _talk_after(e, events),
                    "duration": clips.get(e.clip, {}).get("duration"),
                    "thumb": _find_thumb(root, dirs, e.clip, e.t0, e.kind)})
    return out


def thumb_path(out_dir: Path, rel: str) -> Path:
    """A contact sheet under candidates/, only '<folder>/<file>.jpg' and only if it really lies there."""
    parts = rel.split("/")
    if len(parts) != 2 or any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts) \
            or not parts[1].lower().endswith((".jpg", ".jpeg")):
        raise ReviewError("not found", 404)
    root = (out_dir / "candidates").resolve()
    p = (root / parts[0] / parts[1]).resolve()
    if root not in p.parents or not p.is_file():  # resolve() also catches symlinks pointing elsewhere
        raise ReviewError("not found", 404)
    return p


def highlight_output(out_dir: Path) -> Path:
    p = out_dir / HIGHLIGHT_DIR / "highlight.mp4"
    if not p.is_file():
        raise ReviewError("no rendered highlight yet", 404)
    return p


def _atomic_write(path: Path, write) -> None:
    """write(tmp_path) into a temp file next to `path`, then replace: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _number(body: dict, name: str, default: float, lo: float, hi: float) -> float:
    v = body.get(name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise ReviewError(f"{name} must be a number from {lo:g} to {hi:g}")
    return float(v)


def _validate_pick(body: dict) -> dict:
    items = body.get("items", [])
    if not isinstance(items, list) or len(items) > MAX_PICK:
        raise ReviewError(f"items must be a list of at most {MAX_PICK}")
    keys = []
    for it in items:
        try:
            clip, t0, kind = it["clip"], it["t0"], it["kind"]
        except (KeyError, TypeError):
            raise ReviewError("each item needs clip, t0, kind")
        if not isinstance(clip, str) or not isinstance(kind, str) or isinstance(t0, bool) or not isinstance(t0, (int, float)):
            raise ReviewError("each item needs clip, t0, kind")
        keys.append({"clip": clip, "t0": float(t0), "kind": kind,
                     **{n: _number(it, n, 0, 0, MAX_PAD_S) for n in ("pre", "post") if n in it}})  # own padding, optional
    return {"items": keys, "pre": _number(body, "pre", DEFAULT_PRE, 0, MAX_PAD_S),
            "post": _number(body, "post", DEFAULT_POST, 0, MAX_PAD_S),
            "target": _number(body, "target", DEFAULT_TARGET, 1, MAX_TARGET_S)}


def _resolve_pick(out_dir: Path, pick: dict) -> tuple[list[tuple], list[dict]]:
    """[(Event, Segment, key)] in the picked order, and the picked keys that no longer resolve (dropped).

    An item's own pre/post win over the pick's defaults."""
    _, clips = load_clips(out_dir)
    durations = {c: i["duration"] for c, i in clips.items()}
    utc_starts = {c: i.get("utc_start") for c, i in clips.items()}
    pickable = _pickable_events(out_dir)
    kept, dropped, seen = [], [], set()
    for k in pick["items"]:
        e = next((e for e in pickable if (e.clip, e.kind) == (k["clip"], k["kind"]) and abs(e.t0 - k["t0"]) <= 0.005), None)
        built = segments.build([e], durations, utc_starts, k.get("pre", pick["pre"]), k.get("post", pick["post"])) \
            if e and e.clip in durations else []
        if not built:
            dropped.append(k)
        elif id(e) not in seen:  # the same event twice would just repeat a clip
            seen.add(id(e))
            kept.append((e, built[0], k))
    return kept, dropped


def _pick_state(pick: dict, kept: list[tuple], dropped: list[dict]) -> dict:
    items = [{"clip": e.clip, "t0": e.t0, "kind": e.kind, "start": round(s.start, 2), "end": round(s.end, 2),
              "duration": round(s.end - s.start, 2),
              "pre": k.get("pre", pick["pre"]), "post": k.get("post", pick["post"]),
              "own_pre": "pre" in k, "own_post": "post" in k} for e, s, k in kept]
    saved = [{"clip": e.clip, "t0": e.t0, "kind": e.kind, **{n: k[n] for n in ("pre", "post") if n in k}} for e, _, k in kept]
    return {"pick": {**pick, "items": saved},
            "items": items, "total": round(sum(i["duration"] for i in items), 2), "dropped": dropped}


def read_pick(out_dir: Path) -> dict:
    path = out_dir / HIGHLIGHT_DIR / "pick.json"
    if not path.is_file():
        return {"items": [], "pre": DEFAULT_PRE, "post": DEFAULT_POST, "target": DEFAULT_TARGET}
    return _validate_pick(json.loads(path.read_text()))


def highlight_state(out_dir: Path) -> dict:
    """Everything the page needs. Read-only: a vanished pick is reported, and only dropped on the next save."""
    pick = read_pick(out_dir)
    kept, dropped = _resolve_pick(out_dir, pick)
    return {"candidates": candidates(out_dir), "exists": (out_dir / HIGHLIGHT_DIR / "pick.json").is_file(),
            **_pick_state(pick, kept, dropped)}


def save_pick(out_dir: Path, body: dict) -> dict:
    """Save the pick and rewrite segments.json from it: one segment per jump, in the picked order.

    Never touches labels.csv.
    """
    pick = _validate_pick(body)
    kept, dropped = _resolve_pick(out_dir, pick)
    state = _pick_state(pick, kept, dropped)
    d = out_dir / HIGHLIGHT_DIR
    _atomic_write(d / "pick.json", lambda t: t.write_text(json.dumps(state["pick"], indent=2) + "\n"))
    _atomic_write(d / "segments.json", lambda t: segments.write_segments_json(t, [s for _, s, _ in kept]))
    return state


class _Lines:
    """Stands in for stdout while rendering: keeps the printed lines for the status endpoint."""

    def __init__(self, job):
        self.job, self.buf = job, ""

    def write(self, s):
        self.buf += s
        *done, self.buf = self.buf.split("\n")
        with self.job.lock:
            self.job.lines += done
        return len(s)

    def flush(self):
        pass


class RenderJob:
    """At most one render at a time: 4K decode and encode saturate this laptop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state, self.lines, self.duration, self.error, self.thread = "idle", [], None, None, None

    def start(self, segs, source_dir: Path, out_path: Path) -> None:
        with self.lock:
            if self.state == "running":
                raise ReviewError("a render is already running; wait for it to finish", 409)
            self.state, self.lines, self.duration, self.error = "running", [], None, None
        self.thread = threading.Thread(target=self._run, args=(segs, source_dir, out_path), daemon=True)
        self.thread.start()

    def _run(self, segs, source_dir, out_path):
        from kitecut import render  # lazy: the rating page does not need cv2 and PIL
        try:
            with contextlib.redirect_stdout(_Lines(self)):
                result = render.render(segs, source_dir, out_path, labels=True, zoom=True)
            try:
                duration = render.probe_duration(result)
            except Exception:
                duration = None  # the file is there; only its length is unknown
            with self.lock:
                self.state, self.duration = "done", duration
        except Exception as err:
            with self.lock:
                self.state, self.error = "failed", f"{type(err).__name__}: {err}"

    def status(self, out_dir: Path) -> dict:
        out = out_dir / HIGHLIGHT_DIR / "highlight.mp4"
        with self.lock:
            return {"state": self.state, "lines": list(self.lines), "duration": self.duration, "error": self.error,
                    "has_output": out.is_file(), "output_mtime": out.stat().st_mtime if out.is_file() else None}


def start_render(out_dir: Path, job: RenderJob) -> dict:
    """Render the saved pick (what is in pick.json, not what the page might hold unsaved)."""
    kept, _ = _resolve_pick(out_dir, read_pick(out_dir))
    if not kept:
        raise ReviewError("the highlight is empty; add jumps first")
    source_dir, _ = load_clips(out_dir)
    job.start([s for _, s, _ in kept], source_dir, out_dir / HIGHLIGHT_DIR / "highlight.mp4")
    return {"started": True, "segments": len(kept)}


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Inclusive (start, end) for a single `bytes=` range, None when absent or malformed
    (serve the whole file), ReviewError 416 when it lies outside the file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if not m[1]:  # suffix: last N bytes
        n = int(m[2])
        if n == 0:
            raise ReviewError("range not satisfiable", 416)
        return max(size - n, 0), size - 1
    start = int(m[1])
    end = min(int(m[2]), size - 1) if m[2] else size - 1
    if start >= size or end < start:
        raise ReviewError("range not satisfiable", 416)
    return start, end


def clip_path(out_dir: Path, name: str) -> Path:
    """Source path of a clip, only for names listed in clips.json (no path traversal)."""
    source_dir, clips = load_clips(out_dir)
    if name not in clips:
        raise ReviewError("unknown clip", 404)
    p = source_dir / name
    if not p.is_file():
        raise ReviewError("clip file missing", 404)
    return p


def make_handler(out_dir: Path):
    job = RenderJob()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, status, body: bytes, ctype="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj).encode())

        def _video(self, name):
            self._file(clip_path(out_dir, name), "video/mp4")

        def _file(self, p: Path, ctype: str):
            size = p.stat().st_size
            rng = parse_range(self.headers.get("Range"), size)
            start, end = rng or (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with open(p, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        buf = f.read(min(CHUNK, left))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        left -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser seeks and cancels all the time

        def do_GET(self):
            try:
                path = self.path.split("?")[0]
                if self.path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/highlight":
                    self._send(200, HIGHLIGHT_PAGE.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/events":
                    self._json(200, list_events(out_dir))
                elif path == "/api/highlight":
                    self._json(200, highlight_state(out_dir))
                elif path == "/api/highlight/render":
                    self._json(200, job.status(out_dir))
                elif path.startswith("/thumb/"):
                    self._file(thumb_path(out_dir, unquote(path[len("/thumb/"):])), "image/jpeg")
                elif path == "/highlight/video":
                    self._file(highlight_output(out_dir), "video/mp4")
                elif self.path.startswith("/video/"):
                    self._video(self.path[len("/video/"):].split("?")[0])
                else:
                    raise ReviewError("not found", 404)
            except ReviewError as err:
                self._json(err.status, {"error": str(err)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, ValueError, KeyError) as err:
                self._json(500, {"error": str(err)})

        def do_POST(self):
            try:
                if self.path not in ("/api/rate", "/api/highlight/pick", "/api/highlight/render"):
                    raise ReviewError("not found", 404)
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ReviewError("expected application/json", 415)  # blocks cross-site form posts
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if not isinstance(body, dict):
                    raise ReviewError("expected a JSON object")
                if self.path == "/api/rate":
                    self._json(200, rate(out_dir, body))
                elif self.path == "/api/highlight/pick":
                    self._json(200, save_pick(out_dir, body))
                else:
                    self._json(200, start_render(out_dir, job))
            except ReviewError as err:
                self._json(err.status, {"error": str(err)})
            except (OSError, ValueError, KeyError) as err:  # includes bad JSON and bad labels.csv
                self._json(500, {"error": str(err)})

    return Handler


def serve(out_dir: Path, port: int = 8765) -> None:
    out_dir = Path(out_dir)
    for f in ("labels.csv", "clips.json"):
        if not (out_dir / f).is_file():
            raise SystemExit(f"{out_dir / f} not found (run `kitecut analyze` first)")
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(out_dir))
    print(f"review page: http://127.0.0.1:{srv.server_port}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>kitecut review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--line:#d8d8dc;--sel:#e6eefc;
--r0:#8e8e93;--r1:#c58b00;--r2:#2f9e44;--r3:#1c7ed6}
@media(prefers-color-scheme:dark){:root{--bg:#161618;--fg:#f2f2f4;--mut:#9a9aa0;--line:#333338;--sel:#22314d;
--r0:#8e8e93;--r1:#e0a800;--r2:#51cf66;--r3:#4dabf7}}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--fg);
font:14px system-ui,sans-serif}
header{padding:8px 12px;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header .hint{color:var(--mut);margin-left:auto}
.chip{border:1px solid var(--line);border-radius:12px;padding:2px 10px;cursor:pointer;background:none;color:inherit;font:inherit}
.chip.on{background:var(--sel);border-color:var(--r3)}
main{flex:1;display:flex;min-height:0}
#list{width:420px;overflow-y:auto;border-right:1px solid var(--line)}
.row{display:grid;grid-template-columns:1fr 54px 1fr 26px;gap:6px;padding:5px 10px;cursor:pointer;
border-bottom:1px solid var(--line);align-items:center}
.row.sel{background:var(--sel)}
.row span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mut{color:var(--mut)}
.badge{display:inline-block;min-width:22px;text-align:center;border-radius:4px;color:#fff;font-weight:700}
.b0{background:var(--r0)}.b1{background:var(--r1)}.b2{background:var(--r2)}.b3{background:var(--r3)}
#view{flex:1;display:flex;gap:20px;padding:12px;min-width:0;align-items:flex-start}
video{height:calc(100vh - 100px);max-width:60%;background:#000;border-radius:6px}
#info{min-width:0}
#kind{font-size:28px;font-weight:700}
#rating{font-size:96px;font-weight:700;line-height:1.1}
.r0{color:var(--r0)}.r1{color:var(--r1)}.r2{color:var(--r2)}.r3{color:var(--r3)}
#err{color:#e03131;font-weight:600}
</style></head><body>
<header><a href="/highlight">highlight picker</a><span id="chips"></span><span id="count"></span>
<span class="hint">0-3 rate + next · j/k or arrows move · space pause · r replay · after rating run <code>kitecut cut</code> to rebuild the cut list</span></header>
<main><div id="list"></div>
<div id="view"><video id="v" controls muted></video>
<div id="info"><div id="kind"></div><div id="note" class="mut"></div><div id="when" class="mut"></div>
<div id="rating"></div><div id="err"></div></div></div></main>
<script>
const SHOWN=new Set(["jump_self","jump_other","air","crash","talking_to_camera"]);
let all=[],kinds=[],shown=new Set(SHOWN),cur=0,changed=new Set(),seg=null;
const $=id=>document.getElementById(id), v=$("v");
const vis=()=>all.filter(e=>shown.has(e.kind));
function fmt(t){return Math.floor(t/60)+":"+(t%60).toFixed(1).padStart(4,"0")}
function chips(){$("chips").innerHTML="";kinds.forEach(k=>{const b=document.createElement("button");
b.className="chip"+(shown.has(k)?" on":"");b.textContent=k;b.onclick=()=>{shown.has(k)?shown.delete(k):shown.add(k);
cur=0;chips();render(true)};$("chips").append(b)})}
function render(load){const l=vis();if(cur>=l.length)cur=Math.max(0,l.length-1);const list=$("list");list.innerHTML="";
l.forEach((e,i)=>{const r=document.createElement("div");r.className="row"+(i==cur?" sel":"");
r.innerHTML=`<span>${e.clip}</span><span class="mut">${fmt(e.t0)}</span><span class="mut" title="${e.note}">${e.kind} ${e.note}</span><span class="badge b${e.rating}">${e.rating}</span>`;
r.onclick=()=>{cur=i;render(true)};list.append(r)});
$("count").textContent=l.length?`${cur+1} of ${l.length} · ${changed.size} changed`:"no events";
const e=l[cur];if(!e)return;
$("kind").textContent=e.kind;$("note").textContent=e.note;$("when").textContent=`${e.clip} ${fmt(e.t0)}–${fmt(e.t1)}`;
$("rating").textContent=e.rating;$("rating").className="r"+e.rating;
list.children[cur]?.scrollIntoView({block:"nearest"});
if(load)play(e)}
function play(e){const d=e.duration||1e9;seg={a:Math.max(0,e.t0-3),b:Math.min(d,e.t1+4)};
const src="/video/"+encodeURIComponent(e.clip);
const go=()=>{v.currentTime=seg.a;v.play().catch(()=>{})};
if(v.getAttribute("src")!==src){v.src=src;v.addEventListener("loadedmetadata",go,{once:true})}else go()}
v.addEventListener("timeupdate",()=>{if(seg&&v.currentTime>=seg.b)v.currentTime=seg.a});
async function rate(n){const e=vis()[cur];if(!e)return;$("err").textContent="";
try{const r=await fetch("/api/rate",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({index:e.index,rating:n,clip:e.clip,t0:e.t0,kind:e.kind})});
const j=await r.json();if(!r.ok)throw new Error(j.error);
if(e.rating!==n)changed.add(e.index);e.rating=n;
if(cur<vis().length-1)cur++;render(true)}catch(x){$("err").textContent=x.message}}
function move(d){const n=cur+d;if(n>=0&&n<vis().length){cur=n;render(true)}}
document.addEventListener("keydown",ev=>{if(ev.metaKey||ev.ctrlKey||ev.altKey)return;
if("0123".includes(ev.key)&&ev.key.length==1)rate(+ev.key);
else if(ev.key=="ArrowDown"||ev.key=="j"){ev.preventDefault();move(1)}
else if(ev.key=="ArrowUp"||ev.key=="k"){ev.preventDefault();move(-1)}
else if(ev.key==" "){ev.preventDefault();v.paused?v.play():v.pause()}
else if(ev.key=="r"){const e=vis()[cur];if(e)play(e)}});
fetch("/api/events").then(r=>r.json()).then(j=>{all=j.events;kinds=[...new Set(all.map(e=>e.kind))];chips();render(true)});
</script></body></html>
"""


HIGHLIGHT_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>kitecut highlight</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--line:#d8d8dc;--sel:#e6eefc;--card:#f6f6f8;
--r0:#8e8e93;--r1:#c58b00;--r2:#2f9e44;--r3:#1c7ed6;--bad:#e03131}
@media(prefers-color-scheme:dark){:root{--bg:#161618;--fg:#f2f2f4;--mut:#9a9aa0;--line:#333338;--sel:#22314d;--card:#1f1f22;
--r0:#8e8e93;--r1:#e0a800;--r2:#51cf66;--r3:#4dabf7;--bad:#ff6b6b}}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
a{color:var(--r3)}
header{padding:8px 12px;border-bottom:1px solid var(--line);display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header .sp{margin-left:auto}
.chip,button{border:1px solid var(--line);border-radius:12px;padding:2px 10px;cursor:pointer;background:none;color:inherit;font:inherit}
.chip.on{background:var(--sel);border-color:var(--r3)}
button:disabled{opacity:.5;cursor:default}
button.go{background:var(--r3);border-color:var(--r3);color:#fff;font-weight:600}
main{flex:1;display:flex;min-height:0}
#grid{flex:1;overflow-y:auto;padding:10px;display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;align-content:start;grid-auto-rows:max-content}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer;display:flex;flex-direction:column}
.card.sel{border-color:var(--r3);box-shadow:0 0 0 2px var(--r3)}
.card.in{background:var(--sel)}
.th{position:relative;flex:none;aspect-ratio:6/5;background:#000;color:#999;display:flex;align-items:center;justify-content:center;font-size:12px}
.th img{width:100%;height:100%;object-fit:cover;object-position:top}
.pills{position:absolute;left:4px;top:4px;display:flex;flex-direction:column;gap:2px;align-items:flex-start}
.pill.talk{background:#a5338f}
.pill{background:rgba(0,0,0,.72);color:#fff;border-radius:4px;padding:0 5px;font-size:11px;font-weight:700}
.num{position:absolute;right:4px;top:4px;background:var(--r3);color:#fff;border-radius:50%;min-width:22px;height:22px;text-align:center;line-height:22px;font-weight:700}
.meta{flex:none;padding:6px 8px;display:flex;flex-direction:column;gap:2px}
.big{font-size:16px;font-weight:700}
.mut{color:var(--mut)}
.badge{display:inline-block;min-width:22px;text-align:center;border-radius:4px;color:#fff;font-weight:700}
.b0{background:var(--r0)}.b1{background:var(--r1)}.b2{background:var(--r2)}.b3{background:var(--r3)}
.card button{margin-top:4px}
aside{width:400px;border-left:1px solid var(--line);display:flex;flex-direction:column;overflow-y:auto;padding:10px;gap:8px}
#v,#rv{flex:none;width:100%;height:30vh;background:#000;border-radius:6px}
#rv{height:34vh}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input[type=number]{width:62px;background:var(--bg);color:inherit;border:1px solid var(--line);border-radius:6px;padding:2px 4px;font:inherit}
#bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}
#fill{height:100%;background:var(--r2)}
#fill.over{background:var(--r1)}
#chosen{list-style:none;margin:0;padding:0;min-height:90px;flex:none;border:1px solid var(--line);border-radius:6px}
#chosen li{display:flex;flex-wrap:wrap;gap:2px 6px;align-items:center;padding:4px 6px;border-bottom:1px solid var(--line);cursor:grab}
#chosen .pp{flex:0 0 100%;display:flex;gap:6px;align-items:center;padding-left:18px;font-size:12px;color:var(--mut)}
#chosen .pp .tk{padding:0 6px;font-size:12px}
#chosen .pp input{width:52px;padding:0 3px;font-size:12px}
#chosen .pp input.own{color:var(--r3);border-color:var(--r3);font-weight:700}
#chosen li:focus{outline:2px solid var(--r3);outline-offset:-2px}
#chosen li.over{border-top:3px solid var(--r3)}
#chosen li .t{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#chosen button{padding:0 6px}
#log{max-height:90px;overflow:auto;margin:0;font-size:11px;white-space:pre-wrap;color:var(--mut)}
#err,#note{font-weight:600}
#err{color:var(--bad)}
#drop{color:var(--r1);font-weight:600}
</style></head><body>
<header><a href="/">rating page</a>
<span class="row" id="sorts"></span><span class="row" id="filts"></span><span class="mut" id="count"></span>
<span class="sp mut">click a card to preview it · Add puts it in the highlight · +talk extends a jump over the comment after it · Alt+up/down moves a chosen item</span></header>
<main><div id="grid"></div>
<aside>
<video id="v" controls muted></video>
<div class="row"><label>default before <input id="pre" type="number" step="0.5" min="0" max="30"> s</label>
<label>default after <input id="post" type="number" step="0.5" min="0" max="30"> s</label>
<label>target <input id="target" type="number" step="5" min="1" max="3600"> s</label></div>
<div class="row"><b id="total"></b><span class="mut" id="st"></span></div>
<div id="bar"><div id="fill"></div></div>
<div id="drop"></div>
<ol id="chosen"></ol>
<div class="row"><button id="topn">Start from top</button><input id="n" type="number" min="1" max="50" value="6"><span class="mut">by height</span>
<button id="clear">Clear</button></div>
<div id="err"></div>
<div class="row"><button class="go" id="go">Render highlight</button><span id="rstate" class="mut"></span></div>
<pre id="log"></pre>
<video id="rv" controls hidden></video>
</aside></main>
<script>
const $=id=>document.getElementById(id), v=$("v"), rv=$("rv");
let cands=[],by=new Map(),pick={items:[],pre:2,post:1.5,target:60},own={},dur=new Map(),sort="height",dir=-1,filt="all";
let cur=null,seg=null,seq=0,chain=Promise.resolve(),dragFrom=null,rsrc=null,ranks={};
const key=e=>`${e.clip}|${e.t0.toFixed(2)}|${e.kind}`;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=t=>Math.floor(t/60)+":"+(t%60).toFixed(1).padStart(4,"0");
const when=e=>e.utc?new Date(e.utc).toLocaleString([],{day:"numeric",month:"short",hour:"2-digit",minute:"2-digit"}):"";
const SORTS={height:e=>e.height??-1,airtime:e=>e.airtime??-1,length:e=>e.length,rating:e=>e.rating,time:e=>e.utc||(e.clip+String(e.t0).padStart(8,"0"))};
const err=m=>$("err").textContent=m||"";
const stat=e=>e.height==null?`talking ${e.length.toFixed(1)} s`:`${e.height.toFixed(1)} m ${e.airtime.toFixed(1)} s`;
const eff=k=>({pre:own[k]?.pre??pick.pre,post:own[k]?.post??pick.post});
function win(k){const e=by.get(k),p=pick.items.includes(k)?eff(k):pick;return{a:Math.max(0,e.t0-p.pre),b:Math.min(e.duration||1e9,e.t1+p.post)}}
function itemDur(k){if(dur.has(k))return dur.get(k);const w=win(k);return w.b-w.a}
function ranking(){ranks={};for(const f of ["height","airtime"]){cands.filter(e=>e.height!=null).sort((a,b)=>b[f]-a[f]).slice(0,3).forEach((e,i)=>(ranks[key(e)]??={})[f]=i+1)}}
function bar(){const id=(n,t,fn)=>{$(n).innerHTML="";t.forEach(x=>{const b=document.createElement("button");b.className="chip"+(fn(x)?" on":"");
b.textContent=x+(n=="sorts"&&x==sort?(dir<0?" ↓":" ↑"):"");b.onclick=()=>{n=="sorts"?(x==sort?dir=-dir:(sort=x,dir=x=="time"?1:-1)):filt=x;bar();grid()};$(n).append(b)})};
id("sorts",Object.keys(SORTS),x=>x==sort);id("filts",["all","first","third","talking","talk after"],x=>x==filt)}
function grid(){const f=SORTS[sort];const l=cands.filter(e=>filt=="all"||(filt=="talk after"?e.talk_after:e.person==filt)).sort((a,b)=>(f(a)>f(b)?1:f(a)<f(b)?-1:0)*dir);
$("count").textContent=`${l.length} items`;const g=$("grid");g.innerHTML="";
l.forEach(e=>{const k=key(e),i=pick.items.indexOf(k),r=ranks[k]||{};const c=document.createElement("div");
c.className="card"+(k==cur?" sel":"")+(i>=0?" in":"");
const img=e.thumb?`<img loading="lazy" src="/thumb/${e.thumb.split("/").map(encodeURIComponent).join("/")}">`:"no thumbnail";
c.innerHTML=`<div class="th">${img}<span class="pills">${r.height?`<span class="pill">height #${r.height}</span>`:""}${r.airtime?`<span class="pill">air #${r.airtime}</span>`:""}${e.talk_after?`<span class="pill talk">${e.talk_after.kind} +${Math.round(e.talk_after.start)} s</span>`:""}</span>${i>=0?`<span class="num">${i+1}</span>`:""}</div>
<div class="meta"><div><span class="big">${stat(e)}</span> <span class="badge b${e.rating}">${e.rating}</span></div>
<div class="mut">${e.person=="talking"?"talking":e.person+" person"}</div>${e.carrier=="other"?`<div class="mut">friend's camera</div>`:""}<div class="mut">${esc(e.clip)} ${fmt(e.t0)}</div><div class="mut">${when(e)}</div>
<button>${i>=0?"Remove":"Add"}</button></div>`;
c.onclick=ev=>{if(ev.target.tagName=="BUTTON"){toggle(k)}else{cur=k;preview(e);grid()}};g.append(c)})}
function preview(e){seg=win(key(e));
const src="/video/"+encodeURIComponent(e.clip),go=()=>{v.currentTime=seg.a;v.play().catch(()=>{})};
if(v.getAttribute("src")!==src){v.src=src;v.addEventListener("loadedmetadata",go,{once:true})}else go()}
v.addEventListener("timeupdate",()=>{if(seg&&(v.currentTime>=seg.b||v.currentTime<seg.a-0.5))v.currentTime=seg.a});
function toggle(k){const i=pick.items.indexOf(k);i>=0?(pick.items.splice(i,1),delete own[k]):pick.items.push(k);changed()}
function move(i,j){if(j<0||j>=pick.items.length||i==j)return;const [k]=pick.items.splice(i,1);pick.items.splice(j,0,k);changed(k)}
function changed(focus){save();chosen(focus);grid()}
function chosen(focus){const ol=$("chosen");ol.innerHTML="";let total=0;
pick.items.forEach((k,i)=>{const e=by.get(k),d=itemDur(k);total+=d;const li=document.createElement("li");li.draggable=true;li.tabIndex=0;li.dataset.k=k;
li.innerHTML=`<b>${i+1}</b><span class="t">${stat(e)} <span class="mut">${esc(e.clip.replace(/\.MP4$/i,""))} ${fmt(e.t0)}</span></span><span class="mut d"></span>
<button title="move up">↑</button><button title="move down">↓</button><button title="remove">✕</button>
<div class="pp">before <input type="number" step="0.5" min="0" max="30" data-f="pre"> after <input type="number" step="0.5" min="0" max="30" data-f="post"> s <button class="rs" title="back to the default before/after">reset</button>${e.talk_after?`<button class="tk" title="extend to the end of the comment">+talk</button>`:""}</div>`;
const [up,dn,rm,rs,tk]=li.querySelectorAll("button");
if(tk)tk.onclick=()=>{(own[k]??={}).post=Math.min(30,Math.ceil(e.talk_after.end+1));dur.delete(k);if(cur==k)seg={...seg,...win(k)};save();fill()};up.onclick=()=>move(i,i-1);dn.onclick=()=>move(i,i+1);rm.onclick=()=>toggle(k);
rs.onclick=()=>{delete own[k];dur.delete(k);if(cur==k)seg={...seg,...win(k)};save();fill()};
li.querySelectorAll("input").forEach(inp=>{const n=inp.dataset.f;
inp.onfocus=()=>li.draggable=false;inp.onblur=()=>li.draggable=true;
inp.onchange=()=>{const x=parseFloat(inp.value);if(!(x>=0&&x<=30)){inp.value=eff(k)[n];return}
(own[k]??={})[n]=x;dur.delete(k);if(cur==k)seg={...seg,...win(k)};save();fill()}});
li.onclick=ev=>{if(!["BUTTON","INPUT"].includes(ev.target.tagName)){cur=k;preview(e);grid()}};
li.onkeydown=ev=>{if(ev.target.tagName=="INPUT")return;if(ev.altKey&&ev.key=="ArrowUp"){ev.preventDefault();move(i,i-1)}else if(ev.altKey&&ev.key=="ArrowDown"){ev.preventDefault();move(i,i+1)}
else if(ev.key=="Delete"||ev.key=="Backspace"){ev.preventDefault();toggle(k)}};
li.ondragstart=ev=>{dragFrom=i;ev.dataTransfer.effectAllowed="move";ev.dataTransfer.setData("text/plain",String(i))};
li.ondragover=ev=>{ev.preventDefault();li.classList.add("over")};li.ondragleave=()=>li.classList.remove("over");
li.ondrop=ev=>{ev.preventDefault();li.classList.remove("over");const f=dragFrom;dragFrom=null;if(f!==null)move(f,i)};
ol.append(li)});
fill();if(focus){[...ol.children].find(li=>li.dataset.k==focus)?.focus()}}
function fill(){const ol=$("chosen");let total=0;  // refreshes lengths, inputs and total in place, so typing in a row is not interrupted
pick.items.forEach((k,i)=>{const d=itemDur(k);total+=d;const li=ol.children[i];if(!li||li.dataset.k!=k)return;
li.querySelector(".d").textContent=d.toFixed(1)+" s";
li.querySelectorAll("input").forEach(inp=>{const n=inp.dataset.f;if(document.activeElement!==inp)inp.value=eff(k)[n];inp.classList.toggle("own",own[k]?.[n]!=null)});
li.querySelector(".rs").hidden=!(own[k]&&(own[k].pre!=null||own[k].post!=null))});
$("total").textContent=`${pick.items.length} items · ${total.toFixed(1)} s of ${pick.target} s`;
const f=$("fill");f.style.width=Math.min(100,100*total/pick.target)+"%";f.className=total>pick.target?"over":""}
function save(){const my=++seq;$("st").textContent="saving…";err();
const body={items:pick.items.map(k=>{const e=by.get(k);return{clip:e.clip,t0:e.t0,kind:e.kind,...own[k]}}),pre:pick.pre,post:pick.post,target:pick.target};
chain=chain.then(async()=>{const r=await fetch("/api/highlight/pick",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
const j=await r.json();if(!r.ok)throw new Error(j.error);
if(my===seq){dur=new Map(j.items.map(i=>[`${i.clip}|${i.t0.toFixed(2)}|${i.kind}`,i.duration]));$("st").textContent="saved";dropped(j.dropped);fill()}})
.catch(x=>{$("st").textContent="not saved";err(x.message)})}
function dropped(d){$("drop").textContent=d.length?`${d.length} picked item(s) no longer in labels.csv were dropped: ${d.map(k=>k.clip+" "+k.t0.toFixed(1)).join(", ")}`:""}
function num(id,name,lo,hi){const el=$(id);el.value=pick[name];el.onchange=()=>{const n=parseFloat(el.value);
if(!(n>=lo&&n<=hi)){el.value=pick[name];return}pick[name]=n;dur=new Map();if(cur&&seg)seg={...seg,...win(cur)};changed()}}
$("topn").onclick=()=>{own={};const n=Math.max(1,Math.min(50,parseInt($("n").value)||6));
pick.items=cands.filter(e=>e.height!=null).sort((a,b)=>b.height-a.height).slice(0,n).map(key);changed()};
$("clear").onclick=()=>{pick.items=[];own={};changed()};
$("go").onclick=async()=>{err();await chain;try{const r=await fetch("/api/highlight/render",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
const j=await r.json();if(!r.ok)throw new Error(j.error);poll()}catch(x){err(x.message)}};
async function poll(){let s;try{s=await (await fetch("/api/highlight/render")).json()}catch(x){setTimeout(poll,3000);return}
$("go").disabled=s.state=="running";$("log").textContent=s.lines.join("\n");$("log").scrollTop=1e9;
$("rstate").textContent=s.state=="running"?"rendering… (safe to reload the page)":s.state=="done"?`done${s.duration?` · ${s.duration.toFixed(1)} s`:""}`:s.state=="failed"?"failed":"";
if(s.state=="failed")err(s.error);
if(s.has_output&&s.state!="running"){const src="/highlight/video?"+s.output_mtime;if(rsrc!==src){rsrc=src;rv.src=src}rv.hidden=false}
if(s.state=="running")setTimeout(poll,1500)}
document.addEventListener("keydown",ev=>{if(ev.target.tagName=="INPUT")return;if(ev.key==" "){ev.preventDefault();v.paused?v.play():v.pause()}});
fetch("/api/highlight").then(r=>r.json()).then(j=>{cands=j.candidates;cands.forEach(e=>by.set(key(e),e));ranking();
pick={...j.pick,items:j.pick.items.map(i=>`${i.clip}|${i.t0.toFixed(2)}|${i.kind}`).filter(k=>by.has(k))};
j.pick.items.forEach(i=>{const k=`${i.clip}|${i.t0.toFixed(2)}|${i.kind}`;if(by.has(k)&&(i.pre!=null||i.post!=null))own[k]={...i.pre!=null&&{pre:i.pre},...i.post!=null&&{post:i.post}}});
dur=new Map(j.items.map(i=>[`${i.clip}|${i.t0.toFixed(2)}|${i.kind}`,i.duration]));
num("pre","pre",0,30);num("post","post",0,30);num("target","target",1,3600);dropped(j.dropped);
if(!j.exists)$("st").textContent="no pick yet";bar();grid();chosen();poll()});
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m kitecut.review")
    ap.add_argument("out_dir")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    serve(Path(a.out_dir), a.port)
