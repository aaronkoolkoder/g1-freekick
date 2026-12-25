"""Live page for a running training: its numbers, and a fresh clip of what the policy does now.

    python scripts/live.py --runs run1 run2        # then open http://localhost:8765

It follows whichever of the runs wrote to its log last. Clips cost GPU time, so new ones are only made while the page is visible.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "renders/live"
KEYS = {"minutes": "minutes", "attempts": "attempts", "success": "success", "top": "top_rate", "speed": "kick/ball_speed",
        "spin": "kick/sidespin"}

PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>g1-freekick live</title>
<style>
body{background:#141416;color:#eee;font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:960px;padding:24px 16px}
h1{font-size:20px;margin:0}#state,#note{color:#a5a5ab;margin:2px 0 16px}video{width:100%;background:#1d1d20;border-radius:8px;aspect-ratio:16/9}
#numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:16px;margin-bottom:20px}
#numbers b{display:block;font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}#numbers span,label{color:#a5a5ab;font-size:14px}
svg{width:100%;height:160px;background:#1d1d20;border-radius:8px}polyline{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
.goal{stroke:#eee}.top{stroke:#ff8a3d}label .top{color:#ff8a3d}
</style><h1 id=run>Loading</h1><p id=state></p><video id=clip autoplay muted loop playsinline controls></video><p id=note></p><div id=numbers></div>
<label>Goal rate, 0 to 100%, and <span class=top>top-corner rate</span> since this run started</label>
<svg id=chart viewBox="0 0 100 100" preserveAspectRatio=none><polyline class=goal /><polyline class=top /></svg>
<script>
const $=id=>document.getElementById(id);let shown="";
const pct=x=>x==null?"–":Math.round(100*x)+"%",num=(x,d,u)=>x==null?"–":x.toFixed(d)+u;
async function tick(){
 if(document.hidden)return;
 let s;try{s=await(await fetch("state")).json()}catch(e){$("state").textContent="The live page has stopped, or the PC restarted.";return}
 $("run").textContent=s.run?"Training run: "+s.run:"No training run found";
 $("state").textContent=s.age==null?"":s.age<150?"Running, last update "+Math.round(s.age)+" s ago":"No update for "+Math.round(s.age/60)+" min: between stages, or stopped";
 const r=s.rows.at(-1)||{};
 $("numbers").innerHTML=[[pct(r.success),"goals (recent average)"],[pct(r.top),"top-corner shots scored"],[num(r.speed,1," m/s"),"ball speed"],
  [num(r.spin,0," rad/s"),"sidespin"],[r.attempts==null?"–":(r.attempts/1e6).toFixed(2)+" M","kicks so far"],[num(r.minutes,0," min"),"this run"]]
  .map(([v,l])=>`<div><b>${v}</b><span>${l}</span></div>`).join("");
 const end=Math.max(r.minutes||1,.01);
 for(const[c,k]of[["goal","success"],["top","top"]])document.querySelector("polyline."+c).setAttribute("points",
  s.rows.filter(p=>p[k]!=null).map(p=>`${100*p.minutes/end},${98-96*p[k]}`).join(" "));
 $("note").textContent=s.clip.note+(s.busy?" "+s.busy:"");
 if(s.clip.id&&s.clip.id!==shown){shown=s.clip.id;$("clip").src="clip.mp4?"+shown}
}
tick();setInterval(tick,5000);document.addEventListener("visibilitychange",tick);
</script></html>"""

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--port", type=int, default=8765)
p.add_argument("--every", type=float, default=5, help="minutes between clips")
p.add_argument("--lock", default="/tmp/gpu.lock", help="file lock that other GPU jobs hold")
a = p.parse_args()
seen, clip, busy = 0.0, dict(id="", note="The first clip takes a few minutes."), ""


def current():
    logs = [f for r in a.runs if (f := ROOT / "logs" / r / "progress.jsonl").exists() and f.stat().st_size]
    return max(logs, key=lambda f: f.stat().st_mtime, default=None)


def state():
    log, rows = current(), []
    if log:
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:  # the last line may be half written
                continue
            rows.append({k: row.get(v) for k, v in KEYS.items()})
        rows = rows[::len(rows) // 300 + 1] + rows[-1:]
    return dict(run=log and log.parent.name, age=log and time.time() - log.stat().st_mtime, rows=rows, clip=clip, busy=busy)


def make_clip(policy):
    global clip
    WORK.mkdir(parents=True, exist_ok=True)
    mtime = policy.stat().st_mtime
    shutil.copy(policy, WORK / "policy.pt")  # training may replace the file meanwhile
    run = lambda *c: subprocess.run(["flock", "-w", "600", a.lock, sys.executable, *c], cwd=ROOT, check=True, timeout=1500,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True).stdout
    out = run("scripts/record_kicks.py", WORK / "policy.pt", "--tries", "8", "--loft", "1.0", "--out", WORK / "kicks.npz")
    run("scripts/render_videos.py", "--kicks", WORK / "kicks.npz", "--out", WORK / "clips", "--only", "top_corner", "--views", "behind",
        "--no-slow", "--misses", "0", "--workers", "1", "--res", "854", "480")
    (WORK / "clips/top_corner_behind.mp4").replace(WORK / "clip.mp4")
    rate = re.search(r"top_corner\s+goals ([\d.]+)", out)
    note = f"Top-corner kick from {policy.parent.name}, as saved at {time.strftime('%H:%M', time.localtime(mtime))}. The clip shows a goal if there was one"
    clip = dict(id=str(int(time.time())), note=note + (f"; it scored {round(8 * float(rate[1]))} of 8." if rate else "."))


def clips():
    global busy
    done, last = None, 0.0
    while True:
        time.sleep(2)
        log = current()
        saved = [f for n in ("best.pt", "latest.pt", "final.pt") if log and (f := log.parent / n).exists()]
        if not saved or time.time() - seen > 20 or time.time() - last < a.every * 60:
            continue
        policy = max(saved, key=lambda f: f.stat().st_mtime)
        key = (policy, policy.stat().st_mtime)
        if key == done:
            continue
        busy, last = "Making a newer one now.", time.time()
        try:
            make_clip(policy)
            done, busy = key, ""
        except Exception as e:  # keep serving the numbers
            print(e, getattr(e, "stderr", "") or "", flush=True)
            busy = "The last attempt at a newer clip failed; it will try again."


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global seen
        path = self.path.split("?")[0]
        if path == "/":
            return self.reply(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/state":
            seen = time.time()
            return self.reply(json.dumps(state()).encode(), "application/json")
        if path == "/clip.mp4" and (WORK / "clip.mp4").exists():
            return self.reply((WORK / "clip.mp4").read_bytes(), "video/mp4")
        self.send_error(404)

    def reply(self, data, kind):
        code, total = 200, len(data)
        r = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))  # browsers ask for video in ranges
        if r and int(r[1]) < total:
            lo, hi = int(r[1]), min(int(r[2] or total), total - 1)
            code, data = 206, data[lo:hi + 1]
        self.send_response(code)
        if code == 206:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{total}")
        for k, v in (("Content-Type", kind), ("Content-Length", len(data)), ("Accept-Ranges", "bytes"), ("Cache-Control", "no-store")):
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


threading.Thread(target=clips, daemon=True).start()
print(f"http://localhost:{a.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
