# EdgeGuard AI — Real-Time Embedded Anomaly Detection System

## Overview
EdgeGuard AI is a lightweight real-time anomaly detection simulation built with **Flask + NumPy + Server-Sent Events (SSE)**.

It simulates edge IoT nodes (vibration, temperature, current, pressure) and detects anomalies using a **z-score + variance-based scoring system**.

---

## Features
- Real-time streaming dashboard (SSE)
- Multi-node sensor simulation
- Anomaly scoring (0–100 scale)
- Adjustable sensitivity & threshold
- Noise injection for realistic signals
- Live alert system

---

## Tech Stack
- Python 3
- Flask
- NumPy
- Threading
- HTML/CSS/JavaScript (embedded frontend)

---

## Installation

```bash
pip install flask numpy
```

---

## Run Project

```bash
python app.py
```

Then open:

```
http://localhost:5000
```

---

## Project Structure

```
EdgeGuard-AI/
│── app.py
│── README.md
│── requirements.txt
│── .gitignore
```

---

## API Endpoints
- `/` → Web UI
- `/api/state` → Current system state
- `/stream` → Real-time SSE stream

---

## Use Case
This project demonstrates:
- Edge AI simulation
- Streaming analytics
- Real-time anomaly detection
- IoT monitoring concepts

---

## Author
Built for learning & portfolio enhancement.
