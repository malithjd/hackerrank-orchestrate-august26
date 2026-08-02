# Message Notification Router

**HackerRank Orchestrate — August 2026**

Routes every message in `dataset/messages.csv` to **notify**, **digest**, or **mute**, with a
message type, a human-readable reason, a calibrated confidence, and evidence drawn from the
recipient's own message history.

```
python code/run.py     ->     dataset/output.csv   (110 rows, validated on write)
```

| | |
|---|---|
| **action accuracy** | 0.867 (30 labelled exemplars) · **0.929** on the held-out half |
| **message_type accuracy** | 0.800 · 0.643 on the held-out half |
| **unit tests** | 85 / 85 passing |
| **label-free invariants** | 21 / 21 passing |
| **determinism** | byte-identical `output.csv` across reruns |

---

## Architecture

![Architecture](docs/architecture.png)

*Source: [`docs/architecture.excalidraw`](docs/architecture.excalidraw)*

### The one idea everything follows from

> **The model is a witness. The code is the judge.**

A witness describes what they saw. A judge decides what it means. If the witness delivers the
verdict, you can't cross-examine it, you can't appeal it, and you can't explain why any
particular message was suppressed.

So **no prompt in this system ever asks a model for a decision.** There is no `action`,
`message_type`, `confidence`, or `priority` field anywhere in the observation schema. Prompts
ask flat, checkable questions:

- Does this text request an OTP? `true` / `false`
- Is there a same-day deadline? `true` / `false` + the verbatim phrase
- What brand does it claim? `"HDFC Bank"`

A single pure function then turns those observations into a verdict. Every decision carries a
stable `rule_id` and a trace of exactly the features the firing rule read.

---

## Project structure

```
.
├── code/                          # ← the submitted bundle (zipped without dataset/)
│   ├── run.py                     #   entrypoint:  python code/run.py
│   ├── main.py                    #   equivalent entrypoint (AGENTS.md §6.4)
│   ├── requirements.txt           #   pinned dependencies
│   ├── README.md                  #   full technical write-up: signals, rules, threat model,
│   │                              #   eval methodology, de-overfitting log, limitations
│   │
│   ├── router/                    # ── the system ──────────────────────────────────────
│   │   ├── config.py              #   every threshold and band; locates dataset/ by search
│   │   ├── loaders.py             #   CSV loading + schema assertions + ContextStore
│   │   ├── features.py            #   deterministic features (pure pandas, no model)
│   │   ├── schemas.py             #   observation schemas — contain NO decision fields
│   │   ├── observe.py             #   channel orchestration, caching, graceful degradation
│   │   ├── observe_text.py        #   LLM text observation   (claude-opus-5)
│   │   ├── observe_image.py       #   VLM image observation  (OCR + poster genre)
│   │   ├── observe_audio.py       #   ASR transcription      (faster-whisper, local)
│   │   ├── observe_stub.py        #   regex fallback — runs with no API key at all
│   │   ├── cache.py               #   content-hash keyed on-disk cache
│   │   ├── retrieval.py           #   evidence retrieval over the user's own history
│   │   ├── decide.py              #   ★ THE RULE ENGINE — pure, no I/O, no network
│   │   ├── reasons.py             #   reason composition (sender + signal + consequence)
│   │   ├── validate.py            #   output contract validators
│   │   ├── pipeline.py            #   end-to-end orchestration
│   │   └── env.py                 #   .env loader (zero dependencies)
│   │
│   ├── evals/                     # ── measurement ─────────────────────────────────────
│   │   ├── eval_sample.py         #   labelled scoring + A/B holdout split
│   │   ├── eval_invariants.py     #   21 behaviour tests that need no labels
│   │   ├── eval_report.py         #   writes report.md
│   │   └── report.md              #   generated: confusion matrices, rule histogram, traces
│   │
│   └── tests/                     # ── 85 unit tests ───────────────────────────────────
│       ├── test_features.py       #   DND wraparound, trust aggregation, domain matching
│       ├── test_decide.py         #   rule engine on synthetic feature dicts
│       └── conftest.py
│
├── dataset/                       # provided corpus (NOT part of the code bundle)
│   ├── messages.csv               #   110 rows to route
│   ├── output.csv                 #   ← the predictions file
│   ├── sample_messages.csv        #   30 solved exemplars
│   ├── message_history.csv        #   412 past messages (the evidence pool)
│   ├── message_events.csv         #   412 reactions, 1:1 with history
│   ├── users.csv  groups.csv  group_members.csv
│   ├── business_accounts.csv  user_business_history.csv
│   ├── daily_notification_summary.csv
│   └── media/{images,audio}/      #   20 real JPEG/PNG/WebP · 13 real audio clips
│
├── artifacts/                     # generated: cached observations, transcripts, traces
├── docs/                          # architecture diagram (source + PNG)
├── AGENTS.md                      # rules for AI coding tools + transcript logging
└── problem_statement.md           # the challenge specification
```

**`code/` ships without `dataset/`.** `router/config.py` finds the corpus by walking upward for
a directory containing `dataset/messages.csv` — no hardcoded paths, no assumed depth — so the
bundle runs wherever it is unpacked beside a dataset. Override with `ROUTER_DATASET=/path`.

---

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt

# Route all 110 messages. Uses local ASR for voice notes; uses the Claude API
# for text and images when ANTHROPIC_API_KEY is available, and regexes when not.
.venv/bin/python code/run.py

# Fully offline — regexes only, no network, no ASR:
.venv/bin/python code/run.py --stub-observations
```

To enable the LLM/VLM channels, put a key in a root `.env` (gitignored) or export it:

```bash
echo 'ANTHROPIC_API_KEY=...' > .env
```

**It degrades rather than fails.** With no API key the system still produces a valid, validated
110-row `output.csv` using regex observations plus local ASR. Verified by unzipping the bundle
into an empty directory beside a fresh `dataset/` and running it cold.

### Everything else

```bash
.venv/bin/python code/run.py --no-cache       # force re-observation
.venv/bin/python code/run.py --limit 10       # smoke test (does not write output.csv)
.venv/bin/python code/run.py --no-media       # text channel only

.venv/bin/python code/evals/eval_sample.py             # labelled scoring
.venv/bin/python code/evals/eval_sample.py --split B   # held-out half only
.venv/bin/python code/evals/eval_invariants.py         # 21 label-free behaviour tests
.venv/bin/python code/evals/eval_report.py             # writes code/evals/report.md
.venv/bin/python -m pytest code/tests/ -q              # 85 unit tests
```

---

## How a message gets routed

**1. Load & join.** `loaders.py` builds one `ContextStore` and asserts on the way in: 110 unique
message IDs, a 1:1 412-row history⋈events join, every group recipient present in
`group_members`, every `media_id` resolving to a real file.

**2. Observe.** Three independent channels, each emitting typed facts and each carrying its own
`injection_attempt` flag:

| channel | engine | notes |
|---|---|---|
| text | `claude-opus-5` | structured output, schema-validated |
| image | `claude-opus-5` | OCR + poster genre + payment affordances |
| voice | `faster-whisper` | **local** — needs no API key |

Every call is cached under `sha256(prompt_version + model_id + payload)`, so reruns cost nothing
and produce byte-identical output.

**3. Featurize.** Pure pandas, zero model calls: sender trust from shrunk reaction rates,
business legitimacy from account age + reports + a **three-valued** domain comparison, the
user–business relationship, near-duplicate repetition, and a DND window that wraps midnight.

**4. Retrieve evidence.** TF-IDF (char n-grams, so it works across Hinglish and French) + fuzzy
ratio + axis/risk/recency, scored **only over that user's own history**.

**5. Decide.** An ordered cascade; first match wins.

| tier | outcome | contains |
|---|---|---|
| **0** | mute | `R_INJECT` — prompt-injection suppression |
| **1** | mute | safety: credential requests, impersonation, payment pressure |
| **2** | mute | low value: chain forwards, opted-out marketing, repeat dismissals |
| **3** | notify | **gated** — the message must earn the interrupt |
| **4** | digest | the floor |

**6. Validate & write.** `validate.py` refuses to write unless the row count, column order,
vocabularies, confidence bands, and evidence validity all hold.

---

## Two adversarial properties

### Injection is suppressed unconditionally, in any modality

Five prompt-injection attacks are planted in the corpus, each instructing the router to mark the
message `notify`. `R_INJECT` is the **first statement** in `decide()` and returns immediately:

```python
def decide(obs, feat, evidence) -> Decision:
    channel = obs.injection_channel()          # text | image | audio
    if channel is not None:
        return Decision(action="mute", message_type="scam", ...)
    # `feat` has not been read at this point, and never will be on this path
```

Sender trust, business legitimacy, group role, DND and load are not merely *ignored* here — they
are never computed. The returned trace contains only the firing channel and quote, and an
invariant asserts that no sender/business/timing key appears in it.

### Trust is a prior on intent, never a bypass

Tier-1 guards live in a function whose signature does not accept `sender_trust`, `role`,
`verified`, or `biz_risk` — they are unreachable from those guards by construction, not by
convention.

- **`msg_046`** — the family contact with a 0.90 open rate asks for an OTP. Routes to
  **mute / scam** with the *same confidence* as the identical request from a known scammer.
- **`msg_007`** — the maximally trusted society admin posts a potluck update saying "whenever
  convenient". Routes to **digest**. Urgency is earned by the message, not inherited from the
  sender.

---

## Results

Measured on the 30 labelled exemplars, split deterministically into **A (tune, n=16)** and
**B (holdout, n=14)**:

| split | action | message_type | reason token-F1 |
|---|---|---|---|
| A (tuned against) | 0.812 | 0.938 | 0.359 |
| **B (holdout)** | **0.929** | **0.643** | **0.428** |
| ALL (in-sample) | 0.867 | 0.800 | 0.391 |

Action confusion (rows = truth): **no notify is ever a false alarm on a mute row, and no mute row
escapes to notify.**

|  | notify | digest | mute |
|---|---|---|---|
| **notify** | 7 | 2 | 0 |
| **digest** | 0 | 11 | 0 |
| **mute** | 0 | 1 | 9 |

> These 30 rows are **exemplars, not a held-out test set**, and the system was iterated against
> them. Expect the hidden-set score to be lower. The 21 label-free invariants — not this number —
> are what the submission actually rests on. `code/README.md` documents a full de-overfitting
> pass, including a recommendation that was tested and **rejected** on the holdout.

---

## Documentation

| document | contents |
|---|---|
| [`code/README.md`](code/README.md) | Full technical write-up — signal tables, the complete rule cascade, threat model, eval methodology, the de-overfitting log, and honest limitations |
| [`code/evals/report.md`](code/evals/report.md) | Generated report — confusion matrices, rule-firing histogram, lowest-confidence decisions with traces |
| [`problem_statement.md`](problem_statement.md) | The challenge specification |
| [`AGENTS.md`](AGENTS.md) | Rules for AI coding tools + transcript logging |

---

## Design constraints honoured

- No prompt anywhere asks for `action`, `message_type`, `confidence`, or a priority
- `decide.py` imports nothing that touches the network or the filesystem
- `R_INJECT` is the first statement in `decide()` and returns immediately
- All three observation channels carry their own `injection_attempt`; the engine ORs them
- Tier-1 safety guards cannot reference `sender_trust`, `role`, `verified`, or `biz_risk`
- Tier 3 is gated by `interrupt_warranted`; a disclaimed urgency vetoes notify
- Every evidence ID exists in `message_history` **and** belongs to the routing user
- `python code/run.py` is a single command, deterministic on a warm cache, and validates itself
- Media handling degrades gracefully: a failed ASR or VLM call yields a conservative digest
- Every magic number lives in `config.py`
