from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.api.events import event_stream
from backend.experiments.run_experiment import run_experiment

app = FastAPI(title="SentinelFL API", version="0.8")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

results_dir = Path(__file__).parents[2] / "results"
state_lock = threading.Lock()
running: dict[str, str] = {"status": "idle"}

VALID_MODES = {"plaintext", "ckks"}
VALID_PARTITIONS = {"iid", "noniid"}


@app.get("/api/status")
def status():
    with state_lock:
        return dict(running)


@app.get("/api/results")
def results():
    if not results_dir.exists():
        return []
    output = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            output.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    output.sort(key=lambda item: item.get("created_at", 0.0))
    return output


@app.get("/api/results/{run_id}")
def get_result(run_id: str):
    if not run_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid run_id")
    path = results_dir / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/experiment")
async def start_experiment(
    mode: str = "plaintext",
    partition: str = "iid",
    rounds: int = 3,
):
    if mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {sorted(VALID_MODES)}")
    if partition not in VALID_PARTITIONS:
        raise HTTPException(
            status_code=400,
            detail=f"partition must be one of {sorted(VALID_PARTITIONS)}",
        )
    if not (1 <= rounds <= 20):
        raise HTTPException(status_code=400, detail="rounds must be between 1 and 20")

    with state_lock:
        if running["status"] == "running":
            raise HTTPException(status_code=409, detail="An experiment is already running")
        running.clear()
        running.update(status="running", mode=mode, partition=partition)

    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        future = asyncio.run_coroutine_threadsafe(event_stream.publish(event), loop)
        future.result(timeout=5)

    def worker() -> None:
        try:
            result = run_experiment(
                partition_mode=partition,
                rounds=rounds,
                encrypted=(mode == "ckks"),
                on_event=emit,
            )
            with state_lock:
                running.clear()
                running.update(status="completed", run_id=result["run_id"], mode=mode, partition=partition)
        except Exception as exc:
            error_message = str(exc)
            with state_lock:
                running.clear()
                running.update(status="failed", error=error_message, mode=mode, partition=partition)
            try:
                emit({
                    "event_type": "experiment_failed",
                    "timestamp": time.time(),
                    "mode": mode,
                    "partition_mode": partition,
                    "status": "failed",
                    "error": error_message,
                })
            except Exception:
                pass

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
