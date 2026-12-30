# A 66M model that routes support tickets for a fraction of the cost of a frontier call

Bank support teams route every incoming message to one of 77 queues. The obvious build is a call to a
frontier model per message. This is the other build: a 66M-parameter encoder fine-tuned on 9,000
labelled examples, served behind a batching API, measured against the hosted alternative.

Everything below was measured on this machine. Nothing is estimated.

## The task

**Banking77** (PolyAI), the public intent-detection benchmark: 10,003 training messages, 3,080 held-out
test messages, 77 intents, one sentence per message. Examples of the intents: `card_arrival`,
`pending_transfer`, `top_up_failed`, `why_verify_identity`. It is a real routing problem, not a toy
sentiment set, and the classes include several near-duplicates that are hard on purpose.

## Method

- 9,000 rows train, 1,003 rows dev (stratified, seed 13). The dev split alone picked the model; the
  test set was read once, at the end.
- `distilbert-base-uncased`, 66M parameters, classification head over 77 labels.
- Embedding layer frozen, which cut the optimizer state enough to fit in 2 GB of RAM. Everything else
  is trained.
- AdamW, lr 5e-5, batch 16, max sequence length 40, 3 epochs, one CPU thread. No GPU at any point.
- Training cost: 1,689 optimizer steps at a measured 1.05 s/step, so **0.49 vCPU-hours** for the whole
  fine-tune.

## Results on the 3,080-row test set

| metric | value |
|---|---|
| accuracy | **0.9075** |
| macro F1 | **0.9074** |
| throughput, batch 64, 1 vCPU | 58.6 messages/second |

Dev accuracy by epoch: 88.4% → 90.0% → 90.5%. The test number landing just above dev is what you want
to see: no leakage, no selection on the test set.

## Where it is wrong

The errors are not random and they are not mysterious. The weakest classes are the near-duplicates:

| intent | F1 | test n |
|---|---|---|
| balance_not_updated_after_bank_transfer | 0.767 | 40 |
| pending_transfer | 0.780 | 40 |
| transfer_not_received_by_recipient | 0.780 | 40 |
| topping_up_by_card | 0.789 | 40 |
| card_payment_not_recognised | 0.795 | 40 |
| pending_top_up | 0.806 | 40 |

The most common confusion is `pending_top_up` read as `top_up_failed` (9 times), followed by
`why_verify_identity` read as `verify_my_identity` (8), `exchange_via_app` read as
`fiat_currency_support` (7), and `card_payment_not_recognised` read as `compromised_card` (7).

That pattern is the honest limitation of a 66M model on this task: it separates "card has not arrived"
from "card was stolen" fine, and it struggles where the customer's own words do not distinguish between
"still pending" and "failed". A router built on this should send the low-confidence cases to a human
queue rather than guess, which is why the API returns the top three labels with probabilities.

## Serving

`serve.py` is FastAPI with a batch window: requests arriving within 15 ms are run as one forward pass,
up to 32 at a time. 400 requests per level, same single core:

| concurrency | p50 | p95 | p99 | throughput |
|---|---|---|---|---|
| 1 | 54 ms | 67 ms | 73 ms | 18.1 req/s |
| 8 | 128 ms | 182 ms | 193 ms | 59.1 req/s |
| 32 | 611 ms | 667 ms | 668 ms | 55.3 req/s |

Batching triples throughput, then one core is the ceiling: past 8 concurrent, latency queues and
throughput stops rising. That knee is the useful engineering fact here.

## Cost

Inference at batch 64 is 58.6 messages/second on one vCPU, so **1,000 messages cost 17.1 vCPU-seconds
(0.0047 vCPU-hours)**. At any published cloud vCPU rate you can convert that; at $0.02/vCPU-hour, which
is a representative small-instance rate and an assumption rather than a measurement, 1,000 messages
cost about **$0.0001**.

The point of the project is the shape of that number next to a per-token API call, not the fourth
decimal.

## Hosted comparison

Same 231 messages, same label list in the prompt, temperature 0, one message per request, zero-shot
with no examples and no fine-tuning:

| model | params | accuracy | correct |
|---|---|---|---|
| this model, fine-tuned on 9,000 rows | 66M | **90.9%** | 210/231 |
| Gemini 2.5 Flash, zero-shot | not published | 76.2% | 176/231 |

On identical messages the fine-tuned 66M model is 14.7 points ahead of a hosted frontier model used
zero-shot. The cost difference is structural rather than a single number here: the hosted call bills
566 prompt tokens plus its completion on every message, while the small model bills a fraction of one
CPU-second and carries the label list in its weights.

**Read that comparison for what it is.** Fine-tuning on 9,000 in-domain examples against a model
prompted with nothing but the label list is not a fair fight, and any interviewer will say so. A
hosted model given the same 9,000 rows would close much of that gap. The claim this supports is narrow
and real: for a fixed, high-volume classification task, a small model you can train yourself reaches
production accuracy, and you pay for one CPU rather than for tokens on every message. The 231 rows
were measured because the provider's free tier caps requests per model per day; the model's headline
accuracy is the full 3,080-row number above, and 90.9% on the sample agrees with it.

Per-request tokens, measured: 566 prompt tokens and 5.6 completion tokens for the hosted call, because
the 77-label list goes in the prompt on every message. That is the structural cost of the API
approach: the label list is re-sent 3,080 times a month if you route that many messages, and the small
model carries it in its weights instead.

A second hosted model was attempted and dropped: the Groq free tier allows 100 requests per model per
day, and that budget was spent discovering the limit rather than measuring with it. One honest hosted
baseline is worth more than two thin ones.

## Conditions you should know about

- **1 CPU core, 2 GB of RAM, no GPU.** Every timing in this README is from that machine, which is
  slower than anything you would deploy on. The accuracy is not affected by the hardware; the latencies
  are.
- The embedding layer is frozen. Unfreezing it would likely add a fraction of a point and would not fit
  in 2 GB.
- `max_length=40` truncates. Banking77 messages are short, so this touches very few rows, but it is a
  real constraint of the setup.
- One training run was lost to a corrupted checkpoint before saves became atomic (write to a temp file,
  then rename). That is why the trainer does it that way.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers fastapi uvicorn scikit-learn
python train.py --freeze-emb --lr 5e-5 --max-seconds 1e9      # ~30 min on 1 vCPU
python eval_local.py                                          # writes results_local.json
uvicorn serve:app --port 8000                                 # POST /classify {"text": "..."}
python loadtest.py                                            # latency at 1 / 8 / 32 concurrent
```

`data/` holds the Banking77 CSVs as distributed by PolyAI; `./fetch_data.sh` downloads them.
