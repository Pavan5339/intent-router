"""Zero-shot baseline via Google AI Studio (free tier). Resumable, paced."""
import csv, json, os, random, sys, time, urllib.request
from collections import defaultdict

MODEL = sys.argv[1]                      # e.g. gemini-2.5-flash
PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
KEY = [l.split("=", 1)[1].strip() for l in open(".env") if l.startswith("GEMINI_API_KEY")][0]
TAG = MODEL.replace(".", "_")
OUT = f"rawg_{TAG}.jsonl"

rows = list(csv.DictReader(open("data/test.csv")))
cats = sorted({r["category"] for r in rows})
by = defaultdict(list)
for r in rows: by[r["category"]].append(r)
rng = random.Random(11)
sample = []
for c in cats:
    rs = by[c][:]; rng.shuffle(rs)
    sample.extend(rs[:PER_CLASS])
json.dump({"texts": [r["text"] for r in sample], "gold": [r["category"] for r in sample]},
          open(f"sample_{PER_CLASS}perclass.json", "w"), indent=1)

sys_p = ("You are a bank support ticket router. Reply with exactly one intent label from the "
         "list, nothing else.\n\nLabels:\n" + "\n".join(cats))

def call(text):
    body = json.dumps({"system_instruction": {"parts": [{"text": sys_p}]},
                       "contents": [{"parts": [{"text": text}]}],
                       "generationConfig": {"temperature": 0, "maxOutputTokens": 20, "thinkingConfig": {"thinkingBudget": 0}}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={KEY}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                          "User-Agent": "python-requests/2.31"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            cand = d["candidates"][0]
            parts = cand.get("content", {}).get("parts", [])
            out = "".join(p.get("text", "") for p in parts).strip()
            u = d.get("usageMetadata", {})
            return {"out": out, "tin": u.get("promptTokenCount", 0), "tout": u.get("candidatesTokenCount", 0)}
        except Exception as e:
            txt = ""
            try: txt = e.read().decode()[:160]
            except Exception: pass
            if "429" in str(e):
                return {"out": "RATE:" + txt, "tin": 0, "tout": 0}
            if attempt == 3: return {"out": "ERR:" + str(e)[:40] + " " + txt, "tin": 0, "tout": 0}
            time.sleep(6 + attempt * 8)

done = {}
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        if not r["out"].startswith("ERR"): done[r["i"]] = r
todo = [i for i in range(len(sample)) if i not in done]
print(f"items={len(sample)} done={len(done)} todo={len(todo)}", flush=True)
t0 = time.time()
for n, i in enumerate(todo):
    r = call(sample[i]["text"]); r["i"] = i
    if r["out"].startswith("ERR") or r["out"].startswith("RATE"):
        print("STOP:", r["out"][:300], flush=True); break
    time.sleep(float(os.environ.get("PACE", "4")))
    with open(OUT, "a") as f: f.write(json.dumps(r) + "\n")
    done[i] = r
    if (n + 1) % 25 == 0:
        print(f"{len(done)}/{len(sample)} {time.time()-t0:.0f}s {((time.time()-t0)/(n+1)):.2f}s/req", flush=True)

if len(done) == len(sample):
    valid = set(cats)
    preds, tin, tout = [], 0, 0
    for i in range(len(sample)):
        r = done[i]
        o = r["out"].lower().strip(' ."`\n*')
        preds.append(o if o in valid else "UNPARSED")
        tin += r["tin"]; tout += r["tout"]
    gold = [r["category"] for r in sample]
    correct = sum(p == g for p, g in zip(preds, gold))
    res = {"model": MODEL, "n": len(gold), "accuracy": round(correct / len(gold), 4),
           "correct": correct, "unparsed": preds.count("UNPARSED"),
           "prompt_tokens": tin, "completion_tokens": tout, "gold": gold, "pred": preds}
    json.dump(res, open(f"results_{TAG}.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("model", "n", "accuracy", "correct", "unparsed", "prompt_tokens", "completion_tokens")}, indent=1))
