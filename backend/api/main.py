from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.api.events import event_stream
from backend.experiments.run_experiment import run_experiment

app = FastAPI(title="SentinelFL API", version="0.7")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

results_dir = Path(__file__).parents[2] / "results"
running: dict[str, str] = {"status": "idle"}


@app.get("/api/status")
def status():
    return running


@app.get("/api/results")
def results():
    if not results_dir.exists():
        return []
    output = []
    for path in sorted(results_dir.glob("*.json")):
        output.append(json.loads(path.read_text(encoding="utf-8")))
    return output


@app.post("/api/experiment")
def start_experiment(
    mode: str = "plaintext",
    partition: str = "iid",
    rounds: int = 3,
):
    if running["status"] == "running":
        return {"accepted": False, "reason": "An experiment is already running"}

    running.update(status="running", mode=mode, partition=partition)

    def worker():
        try:
            result = run_experiment(
                partition_mode=partition,
                rounds=rounds,
                encrypted=(mode == "ckks"),
            )
            running.update(status="completed", run_id=result["run_id"], mode=mode)
            for event in result["events"]:
                asyncio.run(event_stream.publish(event))
        except Exception as exc:
            running.update(status="failed", error=str(exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return {"accepted": True, "mode": mode, "partition": partition, "rounds": rounds}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        async for event in event_stream.subscribe():
            await websocket.send_json(event)
    except WebSocketDisconnect:
        return
