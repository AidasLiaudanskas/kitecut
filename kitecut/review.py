"""Local review page: watch each event, press 0-3 to rate it. Writes labels.csv in place.

Serves 127.0.0.1 only. The source clips are streamed read-only and only by names listed in
clips.json. Run: python -m kitecut.review OUT_DIR [--port N]
"""

import argparse
import json
import os
import re
import tempfile
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kitecut import segments

CHUNK = 1 << 20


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
            p = clip_path(out_dir, name)
            size = p.stat().st_size
            rng = parse_range(self.headers.get("Range"), size)
            start, end = rng or (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "video/mp4")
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
                if self.path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/events":
                    self._json(200, list_events(out_dir))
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
                if self.path != "/api/rate":
                    raise ReviewError("not found", 404)
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ReviewError("expected application/json", 415)  # blocks cross-site form posts
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if not isinstance(body, dict):
                    raise ReviewError("expected a JSON object")
                self._json(200, rate(out_dir, body))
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
<header><span id="chips"></span><span id="count"></span>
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m kitecut.review")
    ap.add_argument("out_dir")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    serve(Path(a.out_dir), a.port)
