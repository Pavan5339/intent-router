"""Batched intent router: POST /classify {"text": "..."} -> top intent + confidence."""
import asyncio, json, os, time
from collections import deque
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
BATCH_WINDOW_MS = int(os.environ.get("BATCH_WINDOW_MS", "15"))
MAX_BATCH = int(os.environ.get("MAX_BATCH", "32"))

tok = AutoTokenizer.from_pretrained("model/final")
model = AutoModelForSequenceClassification.from_pretrained("model/final").eval()
id2 = model.config.id2label

app = FastAPI(title="intent-router")
queue: deque = deque()
metrics = {"requests": 0, "batches": 0, "latencies": []}


class Req(BaseModel):
    text: str


def _run(batch):
    enc = tok([r["text"] for r, _ in batch], truncation=True, max_length=40,
              padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    probs = logits.softmax(-1)
    top = probs.topk(3, dim=-1)
    for i, (_, fut) in enumerate(batch):
        idx = top.indices[i].tolist()
        fut.set_result([{"intent": id2[j], "confidence": round(top.values[i][k].item(), 4)}
                        for k, j in enumerate(idx)])


async def worker():
    loop = asyncio.get_event_loop()
    while True:
        if not queue:
            await asyncio.sleep(0.002)
            continue
        deadline = time.time() + BATCH_WINDOW_MS / 1000
        while time.time() < deadline and len(queue) < MAX_BATCH:
            await asyncio.sleep(0.002)
        batch = [queue.popleft() for _ in range(min(len(queue), MAX_BATCH))]
        metrics["batches"] += 1
        # run the forward pass off the event loop so concurrency is real
        loop.run_in_executor(None, _run, batch)
        await asyncio.sleep(0)


@app.on_event("startup")
async def _start():
    asyncio.create_task(worker())


@app.post("/classify")
async def classify(r: Req):
    t0 = time.time()
    fut = asyncio.get_event_loop().create_future()
    queue.append(({"text": r.text}, fut))
    out = await fut
    dt = (time.time() - t0) * 1000
    metrics["requests"] += 1
    metrics["latencies"].append(dt)
    return {"top": out, "latency_ms": round(dt, 1)}


@app.get("/health")
async def health():
    return {"ok": True, "labels": len(id2), "queue": len(queue)}


@app.get("/metrics")
async def get_metrics():
    lat = sorted(metrics["latencies"])
    if not lat:
        return {"requests": 0}
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]
    return {"requests": metrics["requests"], "batches": metrics["batches"],
            "mean_batch": round(metrics["requests"] / max(1, metrics["batches"]), 2),
            "p50_ms": round(p(0.5), 1), "p95_ms": round(p(0.95), 1), "p99_ms": round(p(0.99), 1)}
