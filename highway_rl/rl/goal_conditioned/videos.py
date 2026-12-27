"""Render paired dense-policy examples or mixed-policy cross-road failures."""
import argparse
import csv

import numpy as np
import torch

from highway_rl.rendering.goal_conditioned import BLUE, RED, render
from highway_rl.simulation.geometry import HALF, OFFSET, WIDTH, vehicle_overlap_mask
from .analysis.performance.examples import capture, paired_examples, read_crossing
from .config import DENSE, DENSITIES, MIXED, TOTAL_M, TRAFFIC

WEB = MIXED / "videos"
DENSE_WEB = DENSE / "videos"
TASKS = [('Upper ramp','Right',2,'Left ramp → right lane'),
         ('Lower ramp','Left',1,'Right ramp → left lane')]


def gallery(pairs):
    DENSE_WEB.mkdir(parents=True,exist_ok=True)
    report_link = '<a href="../goal_merge.pdf">Evaluation report</a>' if (DENSE / "goal_merge.pdf").is_file() else ""
    sections = []
    for i,pair in enumerate(pairs):
        row = pair[0][0]
        clips = []
        for j, (r, trip) in enumerate(pair):
            stem = f"start{i}-{j}"
            title = f"{r['origin']} → {r['target']}"
            render(DENSE_WEB / f"{stem}.mp4", title, trip, (r["goal_x"], 3.5*j))
            color = BLUE if trip.status == "success" else RED
            clips.append(f'''<div><video muted controls playsinline preload="none" poster="{stem}.jpg" src="{stem}.mp4"></video>
    <p>{title} &nbsp; · &nbsp; <b style="color:{color}">{trip.status}</b> in {trip.seconds:.1f} s</p></div>''')
        sections.append(f"""<section><button onclick="playPair(this)">Replay both</button>
          <h2>{row['origin']} · Road {row['road']} · Goal {row['goal_x']:.1f} m</h2>
          <article>{''.join(clips)}</article></section>""")
    (DENSE_WEB/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Goal-conditioned A2C</title>
    <style>body{font:16px/1.5 system-ui;color:#192d40;margin:4% auto;max-width:1320px;padding:0 3%}
    section{border-top:1px solid #bcc7ce;margin:28px 0}button{float:right;margin:16px 0;padding:8px 14px;
    background:white;color:#1464b3;font:inherit;border:1px solid;cursor:pointer}
    article{display:grid;grid-template-columns:1fr 1fr;gap:20px}video{width:100%}
    @media(max-width:740px){article{grid-template-columns:1fr}}</style>
    <h1>Goal-conditioned A2C · """ + str(TOTAL_M) + """M</h1>""" + report_link + """
    <p>Only the requested lane changes within each pair. Orange marks Ego. The green line marks the target.
    At first crossing the full vehicle must be in the target lane with absolute heading error below 5°.</p>"""+''.join(sections)+"""
    <script>async function playPair(b){
    const pair=[...b.parentElement.querySelectorAll('video')];
    document.querySelectorAll('video').forEach(v=>v.pause());
    await Promise.all(pair.map(v=>new Promise(resolve=>{
    v.currentTime=0;if(v.readyState>=3) resolve();else{v.oncanplay=resolve;v.load()}})));
    pair.forEach(v=>v.play())}</script></html>""")


def replay(row, task, title):
    road = int(row['road'])
    level = DENSITIES.index(row['density'])
    gx, gy = float(row["goal_x"]), 3.5 * (task % 2)
    trip = capture(row, "mixed", TRAFFIC[level])
    x, y, psi, v, _ = trip.states[-1]
    status = trip.status
    assert status == row["status"] and trip.seconds == float(row["seconds"])
    assert abs(x-float(row['distance']))<1e-7
    stem = f'{level}-{road}-{task}'
    render(WEB / f"{stem}.mp4", title, trip, (gx, gy))
    c,s = np.cos(psi),np.sin(psi)
    if status=='miss':
        excess = abs(y+OFFSET*s-gy)+HALF*abs(s)+WIDTH*abs(c)-1.75
        note = (f'{excess:.2f} m of Ego’s footprint outside the target lane.' if excess>0 else
                'Fully in the target lane.')+f' Heading error {abs(np.degrees(psi)):.1f}°.'
    elif status=='timeout':
        note = f'{gx-x:.1f} m short of the goal at 20 s. Final speed {v:.1f} m/s.'
    else:
        dx = trip.traffic_x[-1]+OFFSET-x-OFFSET*c
        dy = np.array([0,3.5])[:,None]-y-OFFSET*s
        hits = np.argwhere(vehicle_overlap_mask(dx, dy, c, s))
        lane,j = hits[0]
        note = f'Contact in the {("right","left")[lane]} lane. Other car’s center {abs(dx[lane,j]):.1f} m {("ahead" if dx[lane,j]>=0 else "behind")} at impact.'
    print(stem,note,flush=True)
    return f'''<section><h3>Road {road} · {row["density"]} traffic · Goal {gx:.1f} m</h3>
    <video controls muted playsinline preload="none" poster="{stem}.jpg" src="{stem}.mp4"></video>
    <p><strong>{float(row["seconds"]):.1f} s</strong> &nbsp; {note}</p></section>'''


def failures():
    WEB.mkdir(parents=True,exist_ok=True)
    with (MIXED/'matched.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['policy']=='Mixed']
    blocks=[]
    for name,density,status,field,q in [
            ('Early collision','Original','collision','seconds',.15),
            ('Late collision','Original','collision','seconds',.9),
            ('Sparse traffic collision','Sparse','collision','seconds',.55),
            ('Missed target','Sparse','miss','goal_x',.5),
            ('Timeout','Original','timeout','distance',.5)]:
        clips=[]
        for origin,target,task,title in TASKS:
            candidates=[r for r in rows if (r['origin'],r['target'],r['density'],r['status'])==
                        (origin,target,density,status)]
            candidates.sort(key=lambda r:float(r[field]))
            clips.append(replay(candidates[int(q*len(candidates))],task,title))
        blocks.append(f'<article><button onclick="both(this)">Replay both</button><h2>{name}</h2><div>{"".join(clips)}</div></article>')
    (WEB/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Cross-road failures · 60M</title>
    <style>body{margin:3% auto;padding:0 3%;max-width:1360px;font:16px/1.45 system-ui;color:#192d40}
    h1,h2,h3,p{margin:.4em 0}h3{font-size:1em}article{margin:28px 0;border-top:1px solid #b5c6d4;padding-top:14px}
    div{display:grid;grid-template-columns:1fr 1fr;gap:26px}video{width:100%;display:block}
    button,select{float:right;font:inherit;color:#1464b3;background:white;padding:6px 12px;border:1px solid;cursor:pointer}
    strong{color:#a43d23}small{color:#1464b3;font-weight:600}section{min-width:0}
    @media(max-width:800px){div{grid-template-columns:1fr}button,select{float:none}}</style>
    <small>GOAL-CONDITIONED A2C &nbsp; / &nbsp; MIXED DENSITY &nbsp; / &nbsp; 60M</small>
    <h1>Cross-road failures</h1>
    <select aria-label="Playback speed" onchange="speed=+this.value;document.querySelectorAll('video').forEach(v=>v.playbackRate=speed)">
    <option value="1">Speed 1×</option><option value=".5">Speed 0.5×</option><option value=".25">Speed 0.25×</option></select>
    <p>Orange is Ego. The green line marks the requested lane at the goal. Left is up on screen.</p>
    <p>Each row shows different roads with the same failure type. At first crossing, the whole car must be in the target lane with heading error below 5°.</p>
    """+''.join(blocks)+"""<script>
    let speed=1;
    document.querySelectorAll('video').forEach(v=>v.onplay=()=>v.playbackRate=speed);
    async function both(btn){
      document.querySelectorAll('video').forEach(v=>v.pause());
      const pair=[...btn.parentElement.querySelectorAll('video')];
      await Promise.all(pair.map(v=>new Promise(resolve=>{
        v.currentTime=0;if(v.readyState>=3)resolve();else{v.oncanplay=resolve;v.load()}
      })));
      pair.forEach(v=>v.play())
    }</script></html>""")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("dense", "mixed"), default="mixed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.policy == "dense":
        gallery(paired_examples(read_crossing(TOTAL_M)))
    else:
        failures()
