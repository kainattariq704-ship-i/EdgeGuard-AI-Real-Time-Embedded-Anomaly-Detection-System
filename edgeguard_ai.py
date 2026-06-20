"""
EdgeGuard AI — Real-Time Embedded Anomaly Detection System
==========================================================
Python stack: Flask (web server) + NumPy (signal math) + threading (background simulation)

Run:
    pip install flask numpy
    python edgeguard_ai.py

Then open:  http://localhost:5000
"""

import json
import math
import random
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
from flask import Flask, Response, jsonify, request

# ── App ────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Node definitions ───────────────────────────────────────────────────────────
NODES = [
    {"id": "node_a", "name": "Node A — Vibration",    "channel": "vibration",    "unit": "g",   "baseline": 1.0,  "noise": 0.3,  "color": "#1d9e75"},
    {"id": "node_b", "name": "Node B — Temperature",  "channel": "temperature",  "unit": "°C",  "baseline": 72.0, "noise": 5.0,  "color": "#378add"},
    {"id": "node_c", "name": "Node C — Current draw", "channel": "current",      "unit": "A",   "baseline": 4.2,  "noise": 0.6,  "color": "#ef9f27"},
    {"id": "node_d", "name": "Node D — Pressure",     "channel": "pressure",     "unit": "bar", "baseline": 8.5,  "noise": 1.2,  "color": "#e24b4a"},
]

HISTORY_LEN = 24

# ── Shared state (thread-safe via lock) ────────────────────────────────────────
lock = threading.Lock()

state = {
    "sensitivity":      5,
    "threshold":        60,
    "noise_level":      2,
    "active_channels":  set(n["channel"] for n in NODES),
    "histories":        {n["id"]: deque(maxlen=HISTORY_LEN) for n in NODES},
    "scores":           {n["id"]: 0 for n in NODES},
    "anomaly_total":    0,
    "sample_count":     0,
    "alerts":           deque(maxlen=30),
    "tick":             0,
    "latencies":        deque(maxlen=40),
}

# ── SSE subscribers ────────────────────────────────────────────────────────────
import queue
subscribers: list = []


def broadcast(data: dict):
    """Push a JSON event to all connected SSE clients."""
    msg = f"data: {json.dumps(data)}\n\n"
    dead = []
    for q in subscribers:
        try:
            q.put_nowait(msg)
        except Exception:
            dead.append(q)
    for q in dead:
        subscribers.remove(q)


# ── Anomaly scoring (z-score + variance ensemble) ──────────────────────────────
def compute_anomaly_score(history: list, baseline: float, noise: float, sensitivity: int) -> int:
    if len(history) < 2:
        return 0
    recent = np.array(history[-6:])
    mean   = float(np.mean(recent))
    dev    = float(np.std(recent))
    z      = abs(mean - baseline) / (noise + 1e-6)
    raw    = (z * 18 + dev / (noise + 1e-6) * 10) * (sensitivity / 5)
    return int(min(100, round(raw)))


def inject_anomaly(node: dict, tick: int, sensitivity: int) -> bool:
    period = max(8, 20 - sensitivity)
    return (tick % period == 0) and (random.random() < 0.35 * (sensitivity / 5))


# ── Background simulation thread ───────────────────────────────────────────────
def simulation_loop():
    while True:
        time.sleep(0.8)

        with lock:
            sens       = state["sensitivity"]
            thresh     = state["threshold"]
            nlevel     = state["noise_level"]
            active_ch  = set(state["active_channels"])
            state["tick"] += 1
            tick = state["tick"]

        noise_scale = 1 + nlevel * 0.3
        tick_data   = {}

        for n in NODES:
            if n["channel"] not in active_ch:
                continue

            with lock:
                state["sample_count"] += 1

            is_anomaly = inject_anomaly(n, tick, sens)
            if is_anomaly:
                spike = n["baseline"] * (0.3 + random.random() * 0.4) * (1 if random.random() > 0.5 else -1)
                val   = n["baseline"] + spike + (random.random() - 0.5) * n["noise"] * noise_scale * 2
            else:
                val   = n["baseline"] + (random.random() - 0.5) * n["noise"] * noise_scale * 2
            val = round(val, 2)

            t0 = time.perf_counter()
            with lock:
                state["histories"][n["id"]].append(val)
                hist  = list(state["histories"][n["id"]])
                score = compute_anomaly_score(hist, n["baseline"], n["noise"] * noise_scale, sens)
                state["scores"][n["id"]] = score
            lat = (time.perf_counter() - t0) * 1000  # ms

            with lock:
                state["latencies"].append(lat)

            # fire alert
            alert = None
            if score >= thresh and is_anomaly:
                with lock:
                    state["anomaly_total"] += 1
                sev = "crit" if score >= 85 else "warn"
                msg = (
                    f"Critical deviation on {n['name']}: {val:.2f}{n['unit']} (score {score})"
                    if sev == "crit"
                    else f"Anomaly detected on {n['name']}: {val:.2f}{n['unit']} (score {score})"
                )
                alert = {
                    "severity": sev,
                    "msg":      msg,
                    "ts":       datetime.now().strftime("%H:%M:%S"),
                    "channel":  n["channel"],
                    "node":     n["name"],
                }
                with lock:
                    state["alerts"].appendleft(alert)

            tick_data[n["id"]] = {
                "history": hist,
                "score":   score,
                "last":    val,
                "alert":   alert,
                "node":    n,
            }

        with lock:
            lats   = list(state["latencies"])
            scores = list(state["scores"].values())
            broadcast({
                "type":          "tick",
                "tick":          tick,
                "tick_data":     tick_data,
                "anomaly_total": state["anomaly_total"],
                "sample_count":  state["sample_count"],
                "avg_score":     round(sum(scores) / len(scores)) if scores else 0,
                "avg_latency":   round(sum(lats) / len(lats), 2) if lats else 0,
                "alert_count":   len(state["alerts"]),
            })


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/config", methods=["POST"])
def set_config():
    data = request.get_json(force=True)
    with lock:
        if "sensitivity"  in data: state["sensitivity"]     = int(data["sensitivity"])
        if "threshold"    in data: state["threshold"]       = int(data["threshold"])
        if "noise_level"  in data: state["noise_level"]     = int(data["noise_level"])
        if "active_channels" in data:
            state["active_channels"] = set(data["active_channels"])
    return jsonify({"ok": True})


@app.route("/api/state")
def get_state():
    with lock:
        lats   = list(state["latencies"])
        scores = list(state["scores"].values())
        return jsonify({
            "sensitivity":     state["sensitivity"],
            "threshold":       state["threshold"],
            "noise_level":     state["noise_level"],
            "active_channels": list(state["active_channels"]),
            "anomaly_total":   state["anomaly_total"],
            "sample_count":    state["sample_count"],
            "avg_score":       round(sum(scores) / len(scores)) if scores else 0,
            "avg_latency":     round(sum(lats) / len(lats), 2) if lats else 0,
            "alerts":          list(state["alerts"])[:20],
        })


@app.route("/stream")
def stream():
    q = queue.Queue()
    subscribers.append(q)

    def generate():
        yield "data: {\"type\":\"connected\"}\n\n"
        while True:
            try:
                msg = q.get(timeout=30)
                yield msg
            except Exception:
                yield "data: {\"type\":\"ping\"}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── Embedded HTML (single-file app) ───────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EdgeGuard AI</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg:        #0f0f1a;
    --bg2:       #1a1a2e;
    --bg3:       #16213e;
    --surface:   #1e1e32;
    --border:    rgba(255,255,255,0.08);
    --text:      #e0e0f0;
    --muted:     #8888aa;
    --green:     #1d9e75;
    --blue:      #378add;
    --amber:     #ef9f27;
    --red:       #e24b4a;
    --purple:    #818cf8;
  }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 1.2rem;
  }

  /* ── Header ── */
  .header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 1.2rem;
  }
  .logo { display: flex; align-items: center; gap: 12px; }
  .logo-icon {
    width: 38px; height: 38px; background: var(--bg2);
    border: 1px solid var(--purple); border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
  }
  .logo-text h1 { font-size: 18px; font-weight: 600; color: #c7d2fe; letter-spacing: -0.3px; }
  .logo-text p  { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .status-dot {
    width: 9px; height: 9px; border-radius: 50%; background: var(--green);
    animation: pulse 1.5s infinite; display: inline-block; margin-right: 6px;
  }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.4;transform:scale(1.3)} }
  .status-txt { font-size: 12px; color: var(--muted); }

  /* ── Metric cards ── */
  .metrics { display: grid; grid-template-columns: repeat(4,1fr); gap: 10px; margin-bottom: 1rem; }
  .metric {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  .metric-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .6px; margin-bottom: 6px; }
  .metric-val   { font-size: 26px; font-weight: 600; line-height: 1; }
  .metric-sub   { font-size: 10px; color: var(--muted); margin-top: 4px; }
  .c-green { color: var(--green); }
  .c-blue  { color: var(--blue);  }
  .c-amber { color: var(--amber); }
  .c-red   { color: var(--red);   }
  .c-muted { color: var(--muted); }

  /* ── Node panels ── */
  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 1rem; }
  .panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden;
  }
  .panel-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; border-bottom: 1px solid var(--border);
  }
  .panel-title { font-size: 12px; font-weight: 500; color: var(--text); }
  .badge {
    font-size: 10px; font-weight: 600; padding: 2px 9px;
    border-radius: 20px; letter-spacing: .3px;
  }
  .badge-green  { background: rgba(29,158,117,.15); color: var(--green); border: 1px solid rgba(29,158,117,.3); }
  .badge-blue   { background: rgba(55,138,221,.15); color: var(--blue);  border: 1px solid rgba(55,138,221,.3); }
  .badge-amber  { background: rgba(239,159,39,.15);  color: var(--amber); border: 1px solid rgba(239,159,39,.3); }
  .badge-red    { background: rgba(226,75,74,.15);   color: var(--red);   border: 1px solid rgba(226,75,74,.3); }

  .chart-area { padding: 10px 14px 4px; }
  .bars {
    display: flex; gap: 2px; align-items: flex-end;
    height: 72px; margin-bottom: 4px;
  }
  .bar {
    flex: 1; border-radius: 2px 2px 0 0; min-height: 2px;
    transition: height .35s ease, background .35s ease;
  }
  .last-val { font-size: 10px; color: var(--muted); text-align: right; padding: 0 2px 6px; }

  .score-row { display: flex; align-items: center; gap: 10px; padding: 6px 14px 12px; }
  .score-lbl { font-size: 10px; color: var(--muted); white-space: nowrap; }
  .score-track { flex: 1; height: 5px; background: var(--bg3); border-radius: 3px; overflow: hidden; }
  .score-fill  { height: 100%; border-radius: 3px; transition: width .4s ease, background .4s ease; }
  .score-num { font-size: 12px; font-weight: 600; min-width: 30px; text-align: right; }

  /* ── Bottom row ── */
  .bottom { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

  /* Alert log */
  .alert-panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden;
  }
  .alert-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; border-bottom: 1px solid var(--border);
  }
  .alert-title { font-size: 12px; font-weight: 500; }
  .alert-badge {
    font-size: 10px; background: rgba(226,75,74,.15); color: var(--red);
    border: 1px solid rgba(226,75,74,.3); border-radius: 10px; padding: 1px 8px;
  }
  .alert-list { max-height: 200px; overflow-y: auto; }
  .alert-item {
    display: flex; gap: 10px; padding: 8px 14px;
    border-bottom: 1px solid var(--border);
    animation: fadeIn .25s ease;
  }
  @keyframes fadeIn { from { opacity:0; transform:translateY(-4px) } to { opacity:1; transform:none } }
  .alert-dot { width: 7px; height: 7px; border-radius: 50%; margin-top: 4px; flex-shrink: 0; }
  .dot-crit { background: var(--red); }
  .dot-warn { background: var(--amber); }
  .dot-info { background: var(--blue); }
  .alert-msg  { font-size: 11px; color: var(--text); line-height: 1.4; }
  .alert-meta { font-size: 10px; color: var(--muted); margin-top: 2px; }
  .no-alerts  { padding: 28px; text-align: center; font-size: 11px; color: var(--muted); }

  /* Controls */
  .ctrl-panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  .ctrl-title { font-size: 12px; font-weight: 500; margin-bottom: 14px; color: var(--text); }
  .ctrl-row { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
  .ctrl-lbl  { font-size: 11px; color: var(--muted); width: 130px; flex-shrink: 0; }
  .ctrl-num  { font-size: 11px; color: var(--text); width: 28px; text-align: right; flex-shrink: 0; }
  input[type=range] {
    flex: 1; accent-color: var(--purple); cursor: pointer;
    -webkit-appearance: none; height: 4px; border-radius: 2px;
    background: var(--bg3); outline: none;
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 14px; height: 14px;
    border-radius: 50%; background: var(--purple); cursor: pointer;
  }
  .ch-label { font-size: 10px; color: var(--muted); margin: 6px 0 8px; }
  .toggles { display: flex; gap: 6px; flex-wrap: wrap; }
  .tog {
    font-size: 10px; padding: 4px 12px; border-radius: 20px; cursor: pointer;
    border: 1px solid var(--border); background: var(--bg3); color: var(--muted);
    transition: all .15s; user-select: none;
  }
  .tog.on { background: var(--purple); color: #fff; border-color: var(--purple); }

  .footer {
    text-align: center; font-size: 10px; color: var(--muted);
    padding-top: 1rem; letter-spacing: .3px;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
</style>
</head>
<body>

<div class="header">
  <div class="logo">
    <div class="logo-icon">
      <svg width="20" height="20" viewBox="0 0 18 18" fill="none">
        <polygon points="9,1 17,5 17,13 9,17 1,13 1,5" stroke="#818cf8" stroke-width="1.5" fill="none"/>
        <circle cx="9" cy="9" r="2.5" fill="#818cf8"/>
        <line x1="9" y1="3.5" x2="9" y2="6.5" stroke="#818cf8" stroke-width="1"/>
        <line x1="9" y1="11.5" x2="9" y2="14.5" stroke="#818cf8" stroke-width="1"/>
        <line x1="3.5" y1="6.5" x2="6" y2="8" stroke="#818cf8" stroke-width="1"/>
        <line x1="12" y1="10" x2="14.5" y2="11.5" stroke="#818cf8" stroke-width="1"/>
      </svg>
    </div>
    <div class="logo-text">
      <h1>EdgeGuard AI</h1>
      <p>Real-Time Embedded Anomaly Detection — Python/Flask Backend</p>
    </div>
  </div>
  <div>
    <span class="status-dot" id="sdot"></span>
    <span class="status-txt" id="stxt">Connecting…</span>
  </div>
</div>

<!-- Metric cards -->
<div class="metrics">
  <div class="metric">
    <div class="metric-label">Anomalies detected</div>
    <div class="metric-val c-red"   id="m-anomalies">0</div>
    <div class="metric-sub">since startup</div>
  </div>
  <div class="metric">
    <div class="metric-label">Avg anomaly score</div>
    <div class="metric-val c-muted" id="m-score">—</div>
    <div class="metric-sub">0 – 100 scale</div>
  </div>
  <div class="metric">
    <div class="metric-label">Samples processed</div>
    <div class="metric-val c-green" id="m-samples">0</div>
    <div class="metric-sub" id="m-tick">tick 0</div>
  </div>
  <div class="metric">
    <div class="metric-label">Inference latency</div>
    <div class="metric-val c-blue"  id="m-latency">—</div>
    <div class="metric-sub">NumPy z-score</div>
  </div>
</div>

<!-- Node panels -->
<div class="panels" id="node-panels"></div>

<!-- Bottom row -->
<div class="bottom">
  <div class="alert-panel">
    <div class="alert-header">
      <span class="alert-title">⚡ Alert log</span>
      <span class="alert-badge" id="alert-badge">0 alerts</span>
    </div>
    <div class="alert-list" id="alert-list">
      <div class="no-alerts">No alerts yet — monitoring…</div>
    </div>
  </div>

  <div class="ctrl-panel">
    <div class="ctrl-title">⚙ Detection settings</div>
    <div class="ctrl-row">
      <span class="ctrl-lbl">Sensitivity</span>
      <input type="range" min="1" max="10" value="5" step="1" id="c-sens" oninput="updateCtrl('sensitivity',this,'sens-v')">
      <span class="ctrl-num" id="sens-v">5</span>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-lbl">Anomaly threshold</span>
      <input type="range" min="20" max="90" value="60" step="1" id="c-thresh" oninput="updateCtrl('threshold',this,'thresh-v')">
      <span class="ctrl-num" id="thresh-v">60</span>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-lbl">Noise injection</span>
      <input type="range" min="0" max="10" value="2" step="1" id="c-noise" oninput="updateCtrl('noise_level',this,'noise-v')">
      <span class="ctrl-num" id="noise-v">2</span>
    </div>
    <div class="ch-label">Active sensor channels</div>
    <div class="toggles" id="ch-toggles"></div>
  </div>
</div>

<div class="footer">
  EdgeGuard AI &nbsp;·&nbsp; Python 3 / Flask &nbsp;·&nbsp; NumPy z-score + variance ensemble &nbsp;·&nbsp;
  Server-Sent Events &nbsp;·&nbsp; 4 edge nodes
</div>

<script>
const NODES = [
  {id:'node_a', name:'Node A — Vibration',    channel:'vibration',    unit:'g',   baseline:1.0,  noise:0.3,  badgeClass:'badge-green'},
  {id:'node_b', name:'Node B — Temperature',  channel:'temperature',  unit:'°C',  baseline:72,   noise:5,    badgeClass:'badge-blue'},
  {id:'node_c', name:'Node C — Current draw', channel:'current',      unit:'A',   baseline:4.2,  noise:0.6,  badgeClass:'badge-amber'},
  {id:'node_d', name:'Node D — Pressure',     channel:'pressure',     unit:'bar', baseline:8.5,  noise:1.2,  badgeClass:'badge-red'},
];

let threshold    = 60;
let alertTotal   = 0;
let activeChans  = new Set(['vibration','temperature','current','pressure']);

// ── Build node panels ──────────────────────────────────────────────────────────
function buildPanels() {
  const cont = document.getElementById('node-panels');
  cont.innerHTML = '';
  NODES.forEach(n => {
    cont.innerHTML += `
      <div class="panel" id="panel-${n.id}">
        <div class="panel-header">
          <span class="panel-title">${n.name}</span>
          <span class="badge ${n.badgeClass}" id="badge-${n.id}">nominal</span>
        </div>
        <div class="chart-area">
          <div class="bars" id="bars-${n.id}"></div>
          <div class="last-val" id="lastval-${n.id}">—</div>
        </div>
        <div class="score-row">
          <span class="score-lbl">Anomaly score</span>
          <div class="score-track"><div class="score-fill" id="fill-${n.id}" style="width:0%"></div></div>
          <span class="score-num" id="snum-${n.id}">0</span>
        </div>
      </div>`;
  });
}

// ── Build channel toggles ──────────────────────────────────────────────────────
function buildToggles() {
  const wrap = document.getElementById('ch-toggles');
  wrap.innerHTML = '';
  ['vibration','temperature','current','pressure'].forEach(ch => {
    const btn = document.createElement('button');
    btn.className   = 'tog' + (activeChans.has(ch) ? ' on' : '');
    btn.textContent = ch;
    btn.onclick = () => {
      if (activeChans.has(ch)) { if (activeChans.size > 1) activeChans.delete(ch); }
      else activeChans.add(ch);
      buildToggles();
      fetch('/api/config', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({active_channels: [...activeChans]})
      });
    };
    wrap.appendChild(btn);
  });
}

// ── Score → color ──────────────────────────────────────────────────────────────
function scoreColor(s) {
  if (s >= threshold)          return '#e24b4a';
  if (s >= threshold * 0.65)   return '#ef9f27';
  return '#1d9e75';
}

// ── Render one node from tick data ─────────────────────────────────────────────
function renderNode(nid, data) {
  const n       = NODES.find(x => x.id === nid);
  const hist    = data.history;
  const score   = data.score;
  const lastVal = data.last;

  // bars
  const barsEl = document.getElementById('bars-' + nid);
  if (!barsEl) return;
  const maxDev = Math.max(...hist.map(v => Math.abs(v - n.baseline)), n.noise * 2, 0.1);
  barsEl.innerHTML = '';
  hist.forEach(v => {
    const h   = Math.max(2, Math.round((Math.abs(v - n.baseline) / maxDev) * 66));
    const col = score >= threshold ? '#e24b4a' : Math.abs(v - n.baseline) / (n.noise + .01) > 1.8 ? '#ef9f27' : '#3a3a5c';
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.style.cssText = `height:${h}px;background:${col}`;
    barsEl.appendChild(bar);
  });

  document.getElementById('lastval-' + nid).textContent = `${lastVal.toFixed(2)} ${n.unit}`;

  // score track
  const col = scoreColor(score);
  document.getElementById('fill-' + nid).style.cssText = `width:${score}%;background:${col}`;
  const snum = document.getElementById('snum-' + nid);
  snum.textContent = score;
  snum.style.color = col;

  // badge
  const badge = document.getElementById('badge-' + nid);
  if (score >= threshold) {
    badge.textContent = '⚠ anomaly'; badge.className = 'badge badge-red';
  } else if (score >= threshold * 0.65) {
    badge.textContent = 'elevated';  badge.className = 'badge badge-amber';
  } else {
    badge.textContent = 'nominal';   badge.className = `badge ${n.badgeClass}`;
  }
}

// ── Handle incoming SSE tick ───────────────────────────────────────────────────
function handleTick(d) {
  threshold = parseInt(document.getElementById('c-thresh').value);

  // metrics
  document.getElementById('m-anomalies').textContent = d.anomaly_total;
  const scoreEl = document.getElementById('m-score');
  scoreEl.textContent = d.avg_score;
  scoreEl.className   = 'metric-val ' + (d.avg_score >= threshold ? 'c-red' : d.avg_score >= threshold * .65 ? 'c-amber' : 'c-green');
  document.getElementById('m-samples').textContent = d.sample_count.toLocaleString();
  document.getElementById('m-tick').textContent    = 'tick ' + d.tick;
  const latEl = document.getElementById('m-latency');
  latEl.textContent = d.avg_latency + ' ms';
  latEl.className   = 'metric-val ' + (d.avg_latency > 10 ? 'c-red' : d.avg_latency > 5 ? 'c-amber' : 'c-blue');

  // node panels
  Object.entries(d.tick_data).forEach(([nid, nd]) => renderNode(nid, nd));

  // alerts
  Object.values(d.tick_data).forEach(nd => {
    if (!nd.alert) return;
    alertTotal++;
    document.getElementById('alert-badge').textContent = alertTotal + (alertTotal === 1 ? ' alert' : ' alerts');
    const list = document.getElementById('alert-list');
    if (alertTotal === 1) list.innerHTML = '';
    const item = document.createElement('div');
    item.className = 'alert-item';
    const sev = nd.alert.severity;
    item.innerHTML = `
      <div class="alert-dot dot-${sev}"></div>
      <div>
        <div class="alert-msg">${nd.alert.msg}</div>
        <div class="alert-meta">${nd.alert.ts} · ${nd.alert.channel}</div>
      </div>`;
    list.prepend(item);
    while (list.children.length > 20) list.removeChild(list.lastChild);
  });
}

// ── Controls → POST to Flask ───────────────────────────────────────────────────
function updateCtrl(key, input, labelId) {
  document.getElementById(labelId).textContent = input.value;
  fetch('/api/config', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({[key]: parseInt(input.value)})
  });
}

// ── SSE connection ─────────────────────────────────────────────────────────────
function connect() {
  const es = new EventSource('/stream');
  es.onopen = () => {
    document.getElementById('stxt').textContent = 'System nominal — 4 nodes online';
    document.getElementById('sdot').style.background = '#1d9e75';
  };
  es.onmessage = e => {
    const d = JSON.parse(e.data);
    if (d.type === 'tick') handleTick(d);
  };
  es.onerror = () => {
    document.getElementById('stxt').textContent = 'Reconnecting…';
    document.getElementById('sdot').style.background = '#ef9f27';
    es.close();
    setTimeout(connect, 2000);
  };
}

// ── Boot ───────────────────────────────────────────────────────────────────────
buildPanels();
buildToggles();
connect();
</script>
</body>
</html>
"""

# ── Start simulation thread & run server ───────────────────────────────────────
if __name__ == "__main__":
    sim_thread = threading.Thread(target=simulation_loop, daemon=True)
    sim_thread.start()
    print("\n" + "="*55)
    print("  EdgeGuard AI — Python/Flask Anomaly Detection")
    print("  http://localhost:5000")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
