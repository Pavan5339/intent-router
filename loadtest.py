import json, random, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

rows = [r for r in __import__("csv").DictReader(open("data/test.csv"))]
random.Random(3).shuffle(rows)
texts = [r["text"] for r in rows[:400]]
URL = "http://127.0.0.1:8000/classify"

def one(t):
    body = json.dumps({"text": t}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        json.loads(r.read())
    return (time.time() - t0) * 1000

# warm up
for t in texts[:20]: one(t)

for conc in (1, 8, 32):
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        lat = list(ex.map(one, texts))
    wall = time.time() - t0
    lat.sort()
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]
    print(f"concurrency={conc} n={len(texts)} wall={wall:.1f}s rps={len(texts)/wall:.1f} "
          f"p50={p(0.5):.0f}ms p95={p(0.95):.0f}ms p99={p(0.99):.0f}ms", flush=True)
