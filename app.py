
# EdgeGuard AI — Real-Time Embedded Anomaly Detection System
# ==========================================================
# Python stack: Flask (web server) + NumPy (signal math) + threading (background simulation)

# Run:
#     pip install flask numpy
#     python app.py

# Then open:  http://localhost:5000


import json
import math
import random
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
from flask import Flask, Response, jsonify, request

app = Flask(__name__)

NODES = [
    {"id": "node_a", "name": "Node A — Vibration", "channel": "vibration", "unit": "g", "baseline": 1.0, "noise": 0.3, "color": "#1d9e75"},
    {"id": "node_b", "name": "Node B — Temperature", "channel": "temperature", "unit": "°C", "baseline": 72.0, "noise": 5.0, "color": "#378add"},
    {"id": "node_c", "name": "Node C — Current draw", "channel": "current", "unit": "A", "baseline": 4.2, "noise": 0.6, "color": "#ef9f27"},
    {"id": "node_d", "name": "Node D — Pressure", "channel": "pressure", "unit": "bar", "baseline": 8.5, "noise": 1.2, "color": "#e24b4a"},
]

HISTORY_LEN = 24

lock = threading.Lock()

state = {
    "sensitivity": 5,
    "threshold": 60,
    "noise_level": 2,
    "active_channels": set(n["channel"] for n in NODES),
    "histories": {n["id"]: deque(maxlen=HISTORY_LEN) for n in NODES},
    "scores": {n["id"]: 0 for n in NODES},
    "anomaly_total": 0,
    "sample_count": 0,
    "alerts": deque(maxlen=30),
    "tick": 0,
    "latencies": deque(maxlen=40),
}

import queue
subscribers = []

def broadcast(data):
    msg = f"data: {json.dumps(data)}\n\n"
    dead = []
    for q in subscribers:
        try:
            q.put_nowait(msg)
        except:
            dead.append(q)
    for q in dead:
        subscribers.remove(q)

def compute_anomaly_score(history, baseline, noise, sensitivity):
    if len(history) < 2:
        return 0
    recent = np.array(history[-6:])
    mean = float(np.mean(recent))
    dev = float(np.std(recent))
    z = abs(mean - baseline) / (noise + 1e-6)
    raw = (z * 18 + dev / (noise + 1e-6) * 10) * (sensitivity / 5)
    return int(min(100, round(raw)))

def inject_anomaly(node, tick, sensitivity):
    period = max(8, 20 - sensitivity)
    return (tick % period == 0) and (random.random() < 0.35 * (sensitivity / 5))

def simulation_loop():
    while True:
        time.sleep(0.8)
        with lock:
            sens = state["sensitivity"]
            thresh = state["threshold"]
            nlevel = state["noise_level"]
            active_ch = set(state["active_channels"])
            state["tick"] += 1
            tick = state["tick"]

        noise_scale = 1 + nlevel * 0.3
        tick_data = {}

        for n in NODES:
            if n["channel"] not in active_ch:
                continue

            with lock:
                state["sample_count"] += 1

            is_anomaly = inject_anomaly(n, tick, sens)

            if is_anomaly:
                spike = n["baseline"] * (0.3 + random.random() * 0.4)
                spike *= 1 if random.random() > 0.5 else -1
                val = n["baseline"] + spike + (random.random() - 0.5) * n["noise"] * noise_scale * 2
            else:
                val = n["baseline"] + (random.random() - 0.5) * n["noise"] * noise_scale * 2

            val = round(val, 2)

            with lock:
                state["histories"][n["id"]].append(val)
                hist = list(state["histories"][n["id"]])
                score = compute_anomaly_score(hist, n["baseline"], n["noise"] * noise_scale, sens)
                state["scores"][n["id"]] = score

            if score >= thresh and is_anomaly:
                with lock:
                    state["anomaly_total"] += 1
                    state["alerts"].appendleft({
                        "severity": "crit" if score >= 85 else "warn",
                        "msg": f"Anomaly detected on {n['name']} ({val})",
                        "ts": datetime.now().strftime("%H:%M:%S"),
                        "channel": n["channel"]
                    })

            tick_data[n["id"]] = {
                "history": hist,
                "score": score,
                "last": val,
                "node": n
            }

        broadcast({
            "type": "tick",
            "tick": tick,
            "tick_data": tick_data,
            "anomaly_total": state["anomaly_total"],
            "sample_count": state["sample_count"],
            "avg_score": round(sum(state["scores"].values()) / len(state["scores"])),
            "avg_latency": 0
        })

@app.route("/")
def index():
    return "EdgeGuard AI Running"

@app.route("/api/state")
def get_state():
    with lock:
        return jsonify(state)

@app.route("/stream")
def stream():
    q = queue.Queue()
    subscribers.append(q)

    def gen():
        yield "data: {\"type\":\"connected\"}\n\n"
        while True:
            try:
                yield q.get(timeout=30)
            except:
                yield "data: {\"type\":\"ping\"}\n\n"

    return Response(gen(), mimetype="text/event-stream")

if __name__ == "__main__":
    threading.Thread(target=simulation_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5000)
