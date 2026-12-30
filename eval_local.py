import csv, json, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(1)

rows = list(csv.DictReader(open("data/test.csv")))
tok = AutoTokenizer.from_pretrained("model/final")
model = AutoModelForSequenceClassification.from_pretrained("model/final").eval()
cats = json.load(open("model/labels.json"))
id2 = {i: c for i, c in enumerate(cats)}
name2id = {c: i for i, c in enumerate(cats)}
model.config.id2label = id2
model.config.label2id = name2id
model.config.save_pretrained("model/final")

texts = [r["text"] for r in rows]
gold = [name2id[r["category"]] for r in rows]

preds, t0 = [], time.time()
with torch.no_grad():
    for i in range(0, len(texts), 64):
        b = tok(texts[i:i+64], truncation=True, max_length=40, padding=True, return_tensors="pt")
        preds.extend(model(**b).logits.argmax(-1).tolist())
wall = time.time() - t0

acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
# per-class precision/recall/f1
from collections import defaultdict
tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int)
for p, g in zip(preds, gold):
    if p == g: tp[g] += 1
    else: fp[p] += 1; fn[g] += 1
per = {}
for c in set(gold):
    P = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
    R = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    per[id2[c]] = {"n": tp[c] + fn[c], "precision": round(P, 3), "recall": round(R, 3), "f1": round(F, 3)}
macro_f1 = sum(v["f1"] for v in per.values()) / len(per)
conf = defaultdict(int)
for p, g in zip(preds, gold):
    if p != g: conf[(id2[g], id2[p])] += 1
top_conf = sorted(conf.items(), key=lambda kv: -kv[1])[:10]
worst = sorted(per.items(), key=lambda kv: kv[1]["f1"])[:10]
res = {"n_test": len(gold), "accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4),
       "wall_seconds": round(wall, 1), "docs_per_second": round(len(gold) / wall, 1),
       "worst_classes": worst, "top_confusions": [{"gold": g, "pred": p, "count": c} for (g, p), c in top_conf],
       "per_class": per}
json.dump(res, open("results_local.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("n_test", "accuracy", "macro_f1", "docs_per_second")}, indent=1))
print("worst:", [(k, v["f1"], v["n"]) for k, v in worst[:6]])
print("confusions:", top_conf[:6])
