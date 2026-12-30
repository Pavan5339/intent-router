import argparse, csv, json, os, random, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

p = argparse.ArgumentParser()
p.add_argument("--max-seconds", type=float, default=90)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--maxlen", type=int, default=40)
p.add_argument("--threads", type=int, default=1)
p.add_argument("--model", default="distilbert-base-uncased")
p.add_argument("--out", default="model")
p.add_argument("--freeze-emb", action="store_true")
p.add_argument("--ckpt-every", type=int, default=150)
a = p.parse_args()

torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)

rows = list(csv.DictReader(open("data/train.csv")))
cats = sorted({r["category"] for r in rows})
c2i = {c: i for i, c in enumerate(cats)}
json.dump(cats, open(f"{a.out}/labels.json", "w"))

# stratified 90/10 train/dev split, fixed seed
by_cat = {}
for r in rows:
    by_cat.setdefault(r["category"], []).append(r)
rng = random.Random(13)
tr, dv = [], []
for c, rs in sorted(by_cat.items()):
    rs = rs[:]
    rng.shuffle(rs)
    k = max(1, round(len(rs) * 0.1))
    dv.extend(rs[:k]); tr.extend(rs[k:])
print(f"train={len(tr)} dev={len(dv)} classes={len(cats)}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
cache = f"{a.out}/enc.pt"
if os.path.exists(cache):
    d = torch.load(cache, weights_only=False)
    tr_enc, dv_enc = d["tr"], d["dv"]
else:
    def enc(rs):
        e = tok([r["text"] for r in rs], truncation=True, max_length=a.maxlen,
                padding="max_length", return_tensors="pt")
        e["labels"] = torch.tensor([c2i[r["category"]] for r in rs])
        return e
    tr_enc, dv_enc = enc(tr), enc(dv)
    torch.save({"tr": tr_enc, "dv": dv_enc}, cache)
print("tokenized", flush=True)

model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(cats))
if a.freeze_emb:
    for p_ in model.distilbert.embeddings.parameters():
        p_.requires_grad = False
params = [p_ for p_ in model.parameters() if p_.requires_grad]
print("trainable_params", sum(p_.numel() for p_ in params), flush=True)
opt = torch.optim.AdamW(params, lr=a.lr)
n = len(tr_enc["input_ids"])
steps_per_epoch = (n + a.bs - 1) // a.bs
state = {"epoch": 0, "step": 0}
ck = f"{a.out}/ckpt.pt"
if os.path.exists(ck):
    s = torch.load(ck, weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); state = s["state"]
    print(f"resumed at epoch {state['epoch']} step {state['step']}", flush=True)

def dev_acc():
    model.eval(); correct = 0
    with torch.no_grad():
        for i in range(0, len(dv_enc["input_ids"]), 32):
            b = {k: v[i:i+32] for k, v in dv_enc.items() if k != "labels"}
            pred = model(**b).logits.argmax(-1)
            correct += (pred == dv_enc["labels"][i:i+32]).sum().item()
    model.train()
    return correct / len(dv_enc["input_ids"])

t_start = time.time()
logf = open(f"{a.out}/train_log.jsonl", "a")
order = list(range(n))
rng2 = random.Random(7 + state["epoch"])
rng2.shuffle(order)
while state["epoch"] < a.epochs:
    if time.time() - t_start > a.max_seconds:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        print(f"PAUSED epoch={state['epoch']} step={state['step']}", flush=True)
        raise SystemExit(0)
    i = state["step"]
    idx = order[i * a.bs:(i + 1) * a.bs]
    b = {k: v[idx] for k, v in tr_enc.items()}
    out = model(**b)
    out.loss.backward(); opt.step(); opt.zero_grad()
    state["step"] += 1
    if state["step"] % a.ckpt_every == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    if state["step"] % 50 == 0:
        print(f"e{state['epoch']} s{state['step']}/{steps_per_epoch} loss={out.loss.item():.3f} t={time.time()-t_start:.0f}s", flush=True)
    if state["step"] >= steps_per_epoch:
        acc = dev_acc()
        rec = {"epoch": state["epoch"], "dev_acc": acc, "seconds": round(time.time() - t_start)}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print("EPOCH", rec, flush=True)
        state["epoch"] += 1; state["step"] = 0
        if state["epoch"] < a.epochs:
            order = list(range(n)); rng2 = random.Random(7 + state["epoch"]); rng2.shuffle(order)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

model.save_pretrained(f"{a.out}/final"); tok.save_pretrained(f"{a.out}/final")
print("DONE", flush=True)
