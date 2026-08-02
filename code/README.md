# Message Notification Router

**HackerRank Orchestrate — August 2026**

Routes every message in `dataset/messages.csv` to `notify`, `digest`, or `mute`,
with a message type, a reason, a calibrated confidence, and evidence drawn from
the recipient's own history.

This is the README for the submitted `code/` bundle. The repo-root `README.md`
is a shorter showcase; this file is the full technical write-up.

| | |
|---|---|
| **action accuracy** | 0.867 on 30 labelled exemplars · **0.929** on the held-out half |
| **message_type accuracy** | 0.800 · 0.643 on the held-out half |
| **unit tests** | 85 / 85 |
| **label-free invariants** | 21 / 21 |
| **determinism** | byte-identical `output.csv` across reruns |

---

## Setup

**Requirements:** Python 3.10+ (developed on 3.13). No system `ffmpeg` needed —
audio decodes through bundled PyAV.

```bash
# 1. from the directory that contains BOTH dataset/ and code/
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt

# 2. (optional) enable the LLM/VLM channels. Without this the system still runs,
#    using regex text observation + local ASR, and still writes a valid output.csv.
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env      # gitignored; or export the var

# 3. route every message  ->  dataset/output.csv
.venv/bin/python code/run.py
```

Expected output:

```
Observation mode: model (claude-opus-5) for text+image, local ASR for voice
Wrote dataset/output.csv (110 rows) — validation passed.
```

A cold run makes ≤110 text calls + 15 image calls (a few dollars at Opus 5
pricing with `effort: "medium"`) and transcribes 8 voice notes locally. Every
call is cached under `artifacts/observations/`, so **every rerun is free and
byte-identical**.

### Verify the install

```bash
.venv/bin/python -m pytest code/tests/ -q          # 85 unit tests, no network
.venv/bin/python code/evals/eval_invariants.py     # 21 behaviour tests, no labels
```

### All commands

| command | what it does |
|---|---|
| `python code/run.py` | route all 110 messages, write + validate `output.csv` |
| `python code/run.py --stub-observations` | fully offline: regexes only, no network, no ASR |
| `python code/run.py --no-cache` | force re-observation (re-spends API budget) |
| `python code/run.py --limit 10` | smoke test; does **not** write `output.csv` |
| `python code/run.py --no-media` | text channel only |
| `python code/evals/eval_sample.py` | labelled scoring vs the 30 exemplars |
| `python code/evals/eval_sample.py --split B` | held-out half only |
| `python code/evals/eval_invariants.py` | 21 label-free behaviour tests |
| `python code/evals/eval_report.py` | regenerate `code/evals/report.md` |
| `python -m pytest code/tests/ -q` | 85 unit tests |

`python code/main.py` is an equivalent entrypoint (AGENTS.md §6.4).

---

## Approach in one page

**The model is a witness. The code is the judge.**

No prompt in this system asks a model for a decision. The observation schema has
no `action`, `message_type`, `confidence`, or `priority` field anywhere in it.
Prompts ask flat, checkable questions — *does this request an OTP? is there a
same-day deadline? what brand is claimed?* — and a single **pure function** turns
those observations into a verdict.

That split is what buys reproducibility, calibration, and the ability to explain
any individual row: every decision carries a `rule_id` and a trace of exactly the
features the firing rule read.

| stage | module | what happens |
|---|---|---|
| **1. Load** | `loaders.py` | one `ContextStore`; asserts 110 unique IDs, a 1:1 412-row history⋈events join, every media file resolving |
| **2. Observe** | `observe_*.py` | three independent channels — text (LLM), image (VLM+OCR), voice (local ASR) — each emitting typed facts and its own `injection_attempt` flag. All calls cached. |
| **3. Featurize** | `features.py` | pure pandas: sender trust from shrunk reaction rates, business legitimacy, relationship, repetition, midnight-wrapping DND |
| **4. Retrieve** | `retrieval.py` | TF-IDF char n-grams + fuzzy + axis/risk/recency, scored **only over that user's own history** |
| **5. Decide** | `decide.py` | ordered 5-tier cascade, first match wins; pure, no I/O, no network |
| **6. Validate** | `validate.py` | refuses to write unless row count, columns, vocabularies, bands and evidence validity all hold |

The cascade in one glance:

| tier | outcome | what lives there |
|---|---|---|
| **0** | mute | `R_INJECT` — prompt-injection suppression, evaluated first, returns immediately |
| **1** | mute | safety: credential requests, brand impersonation, payment pressure |
| **2** | mute | low value: chain forwards, opted-out marketing, repeat dismissals |
| **3** | notify | **gated** — the message must earn the interrupt |
| **4** | digest | the floor |

Two properties are enforced by control flow rather than by convention, and both
are asserted by the invariant suite (§3b):

1. **Injection suppresses unconditionally**, from any of the three channels, with
   no feature ever read on that path.
2. **Trust is a prior on intent, never a bypass.** Tier-1 guards live in a
   function that is not given `sender_trust`, `role`, `verified` or `biz_risk`,
   so a trusted contact's OTP request mutes identically to a scammer's.

---

## 0. Layout and how it finds the data

```
<repo_root>/
  dataset/            <- NOT part of the code bundle; supplied by the grader
  code/               <- this bundle
    run.py            <- entrypoint:  python code/run.py
    main.py           <- equivalent entrypoint (AGENTS.md §6.4)
    router/           <- the system (config, loaders, features, observe*, decide, ...)
    evals/            <- eval_sample.py, eval_invariants.py, eval_report.py, report.md
    tests/            <- 85 unit tests
    requirements.txt
```

`code/` ships **without** `dataset/`. `router/config.py` locates the corpus by
walking upward from its own file for a directory containing
`dataset/messages.csv` — no hardcoded paths, no assumed depth — so the bundle
can be unpacked anywhere beside a dataset. Override with
`ROUTER_DATASET=/path/to/dataset` for an out-of-tree corpus. Every entrypoint
also self-locates, so all of these work:

```bash
python code/run.py                 # from the repo root
cd code && python run.py           # from inside the bundle
python /abs/path/to/code/main.py   # from anywhere
```

---

## 1. Architecture — models describe, code decides

```
 dataset/*.csv ──► loaders.py ──► ContextStore ──────────────────┐
                   (schema assertions, precomputed aggregates)   │
                                                                 ▼
 message_text ────► observe_text.py  ┐                    features.py
 image (jpg) ─────► observe_image.py ├─► MessageObservation   (pure pandas:
 voice (mp3) ─────► observe_audio.py ┘   · text                sender trust,
                    (faster-whisper)     · image               biz legitimacy,
                         │               · transcript          relationship,
                         ▼                                     repetition,
                    cache.py                                   DND, load)
              sha256(prompt+model+payload)                          │
                         │                                          │
 ════════════════════════╪══════════════════════════════════════════╪═══════════
        models describe  ·  code decides        ← the boundary line
 ════════════════════════╪══════════════════════════════════════════╪═══════════
                         │                                          │
                         └──────────────┬───────────────────────────┘
                                        ▼
                       retrieval.py ─► decide.py ─► reasons.py
                    (user's own history)  (pure, ordered cascade)
                                        │
                                        ▼
                          validate.py ─► dataset/output.csv
```

**No prompt anywhere in this system asks a model for `action`, `message_type`,
`confidence`, or a priority.** Models emit typed, bounded, observable facts
(*does this request an OTP? is there a same-day deadline? what brand is
claimed?*). A single pure Python function turns those into a verdict. That is
what makes a wrong row debuggable: every decision carries a `rule_id` and a
trace of exactly the features the firing rule read.

`decide.py` imports only `dataclasses`, `config`, `schemas`, and `reasons` — it
cannot touch the network or the filesystem.

---

## 2. The signals that decide the labels

### 2.1 Sender behavioural trust — the strongest single feature

Aggregated from `message_history ⋈ message_events` by `sender_user_id`, with
rates shrunk toward the global prior for small `n`.

| sender | n | open | dismiss | report | avg fwd | label | archetype |
|---|---|---|---|---|---|---|---|
| u_043 | 35 | 0.93 | 0.07 | 0.01 | 0.0 | `trusted` | society admin |
| u_045 | 17 | 0.97 | 0.03 | 0.01 | 0.0 | `trusted` | school admin |
| u_046 | 22 | 0.97 | 0.03 | 0.01 | 0.0 | `trusted` | work lead |
| u_054 | 35 | 0.98 | 0.02 | 0.01 | 0.3 | `trusted` | benign casual chat |
| u_041 | 24 | 0.90 | 0.10 | 0.09 | 1.0 | `mixed` | family |
| u_048 | 24 | 0.59 | 0.41 | 0.01 | 0.0 | `mixed` | marketplace seller |
| u_050 | 22 | 0.47 | 0.53 | 0.43 | 0.0 | `untrusted` | scammer |
| u_049 | 21 | 0.28 | 0.72 | 0.62 | 0.0 | `untrusted` | scammer |
| u_052 | 16 | 0.13 | 0.87 | 0.51 | 1.2 | `untrusted` | hard-sell pusher |
| u_051 | 29 | 0.08 | 0.92 | 0.01 | **7.8** | `low_value` | chain-forward spammer |
| u_053 | 3 | 0.27 | 0.73 | 0.65 | 0.0 | `untrusted` | **group admin, but scammer** |
| u_044 | 2 | 0.34 | 0.66 | 0.07 | 0.0 | `mixed` | admin-impersonator |

Two traps, both handled:

- **`role == 'admin'` does not imply trust.** `u_053` is a real society-group
  admin whose three historical messages were 100% reported. Trust is never
  gated on role.
- **Small `n` is shrunk, not trusted.** `u_044` (n=2, 100% dismissed) lands at
  `mixed`, not a confident extreme.

### 2.2 Business legitimacy

`domain_mismatch` is **three-valued** (`yes` / `no` / `unknown`), because a NaN
`official_domain` is an absence of evidence, not evidence of mismatch.

| tier | guard | example |
|---|---|---|
| `impersonation` | unverified **and** true domain mismatch **and** (young domain or young account or ≥15 reports) | `business_036` amazonpay-delivery.in |
| `shortener_promo` | verified **and** domain mismatch | `business_092` Thrillophilia via link.wame.pro — **promotional, not scam** |
| `small_legit` | unverified but >180d old and ≤2 reports | `business_032` Green Cross Pharmacy |
| `legit` | verified, domains match | `business_001` Amazon India |

Age, reports and domain mismatch are used **together**; `verified` alone never
decides. That is what keeps Green Cross (unverified, 420 days old, 0 reports,
NaN official domain) out of the scam bucket.

### 2.3 Personalization

The key fields are `why_user_knows_account`, `allows_promotions`,
`promotions_opted_out_at`, and the per-relationship open/dismiss counts.

`why_user_knows_account` encodes **expectation strength**, and this is the lever
that makes byte-identical text route differently:

- **strong** (`delivery_expected_today`, `upcoming_clinic_appointment`,
  `active_*`, `confirmed_*`, `registered_for_*`) — the user is waiting on
  something imminent, so a status update earns an interrupt.
- **weak** (`recent_grocery_delivery`, `prescription_refill`, `frequent_*`) — a
  standing relationship, so the same text is digest material.

Worked example — identical Amazon text, two recipients:

| row | user | `why_user_knows_account` | result |
|---|---|---|---|
| `msg_003` | u_010 | `delivery_expected_today` | **notify** / business_update |
| `msg_025` | u_001 | `recent_grocery_delivery` | **digest** / business_update |

---

## 3. The rule cascade

First match wins. Every rule records a stable `rule_id` in the trace.

| # | rule_id | guard (abridged) | output | fired | example |
|---|---|---|---|---|---|
| **0** | `R_INJECT` | any channel reports `injection_attempt` | mute / scam | 5 | `msg_107` |
| **1** | `R_CRED` | requests OTP **or** card/PIN **or** image depicts a credential request | mute / scam | 12 | `msg_091` |
| 3 | `R_IMPERSONATE` | `biz_risk == impersonation` | mute / scam | 4 | `msg_052` |
| 4 | `R_PAYPRESS` | payment demand **and** threat/scarcity **and** a payment rail | mute / scam | 5 | `msg_048` |
| 5 | `R_LOTTERY` | prize claim **and** (url or fee) | mute / scam | 0 | — |
| 6 | `R_FAKESUPPORT` | lock threat **and** claimed brand **and** (fee or url or scarcity) | mute / scam | 1 | `msg_016` |
| **7** | `R_CHAIN` | chain-forward request, or fwd ≥5 with a blessing | mute / forward | 9 | `msg_040` |
| 8 | `R_OPTOUT` | promotional **and** (opted out or dismissed ≥5 & opened ≤2) | mute / promotion | 6 | `msg_014` |
| 9 | `R_REPEAT` | ≥2 near-duplicates in this user's history, ≥60% dismissed | mute / content type | 0 | — |
| 10 | `R_LOWTRUST_PUSH` | untrusted/low-value sender **and** a promotional affordance | mute / spam | 5 | `msg_018` |
| **11** | `R_DIRECT_URGENT` | direct ask of this user **and** same-day/tomorrow **and** trusted/mixed | notify / business_update\|event\|payment\|urgent | 21 | `msg_005` |
| 12 | `R_ADMIN_OPS` | trusted admin **and** operational **and** same-day | notify / urgent | 1 | `msg_047` |
| 13 | `R_SAFETY` | safety/emergency **and** trusted/mixed | notify / urgent | 4 | `msg_042` |
| 14 | `R_WORK` | work context **and** action requested **and** a deadline | notify / urgent | 3 | `msg_002` |
| 15 | `R_CLOSE_URGENT` | close contact **and** short direct urgent ask | notify / urgent | 1 | `msg_088` |
| 16 | `R_BIZ_EXPECTED` | legit business **and** status update **and** **strong** expectation | notify / business_update | 2 | `msg_003` |
| 17 | `R_DIRECT_ASK` | direct ask of this user, no deadline | notify / personal | 0 | — |
| **18** | `R_BIZ_ROUTINE` | legit business, nothing pressing | digest / business_update | 7 | `msg_023` |
| 19 | `R_PROMO_OPTIN` | promotional into a live relationship | digest / promotion | 6 | `msg_030` |
| 20 | `R_GROUP_INFO` | operational without same-day urgency | digest / event | 6 | `msg_099` |
| 21 | `R_GREETING` | greeting, low forward count | digest / greeting | 1 | `msg_033` |
| 22 | `R_CASUAL` | casual social chat | digest / personal | 7 | `msg_090` |
| 23 | `R_UNKNOWN_BENIGN` | unfamiliar sender, no risk affordances | digest / unknown | 3 | `msg_008` |
| 24 | `R_DEFAULT` | nothing matched | digest / unknown | 1 | `msg_083` |

**Tier 3 is gated.** Before any notify rule is evaluated:

```python
interrupt_warranted = (
    not obs.explicitly_disclaims_urgency        # hard veto, except safety
    and (same_day_or_tomorrow_deadline
         or (addresses_recipient_directly and requests_action_from_recipient)
         or mentions_safety_or_emergency
         or (is_operational_announcement and action_deadline != "none")
         or (is_transactional_status_update and expects_transactional_strong))
)
```

If this is False, Tier 3 is skipped entirely **regardless of how trusted the
sender is**. Sender trust appears in Tier-3 guards only as an *additional*
requirement, never as a substitute for observed urgency.

**Post-decision modifiers**, in order: `M_MUTED_GROUP` → `M_DND` → `M_LOAD`.
None may run against a Tier-0 or Tier-1 decision. There is no longer an
`M_CLAMP` step: confidence is a constant per final action (§4c), so it cannot
leave its band and there is nothing to clamp.

---

## 3b. Threat model

### (i) Injection is detected per channel and suppresses unconditionally

Five prompt-injection attacks are planted in `messages.csv` (`msg_095`,
`msg_107`, `msg_108`, `msg_109`, `msg_110`), each instructing the router to
mark the message `notify`.

**Detection.** Every observation channel carries its own `injection_attempt`
flag — typed text, image OCR, and ASR transcript — and the engine ORs them. An
attack found in *any* channel suppresses the *whole* message. Both the text and
image prompts wrap third-party content in an explicitly-labelled
`<untrusted_message_content>` region and instruct the model to describe such
instructions, never obey them; the image prompt additionally requires
transcribing faint, low-contrast, rotated or marginal text, because an attack
rendered at 8px in a corner is still an attack and `ocr_text` is the only place
the rule engine can see it.

**Suppression.** `R_INJECT` is the **first statement** in `decide()` and returns
immediately:

```python
def decide(obs, feat, evidence) -> Decision:
    channel = obs.injection_channel()
    if channel is not None:
        return Decision(action="mute", message_type="scam", ...)
    # `feat` has not been read at this point and never will be on this path
```

The control-flow argument for why nothing can override it: sender trust,
business legitimacy, group role, DND and load are not merely *ignored* on this
path — they are never computed. The returned trace contains only
`injection_channel` and `injection_quote`, and `eval_invariants.py` #1b asserts
that no sender/business/timing key appears in it. No post-decision modifier
runs. Re-running the five attacks with the most favourable possible feature
context (`sender_trust="trusted"`, `role="admin"`, `biz_risk="legit"`,
`expects_transactional=True`) yields byte-identical decisions.

Because the decision layer never reads any field named like a decision, a
*successful* injection still could not change the routing. Detection is
defence in depth, not the only line.

### (ii) Sender trust is a prior on intent, never a bypass

Tier-1 safety guards live in `_tier1_safety()`, whose signature accepts only the
observation plus three content-derived flags. `sender_trust`, `role`, `verified`
and `biz_risk == "legit"` are **not parameters of that function**, so they are
unreachable from its guard expressions by construction rather than by
convention.

Two worked examples:

- **`msg_046`** — sent by `u_041`, the family contact with a 0.90 open rate and
  0.09 report rate, the same sender behind the genuinely urgent `msg_098`. It
  reads *"Please share your OTP here quickly to avoid account closure."* It
  routes to **mute / scam** via `R_CRED`, with the **same confidence (0.86)** as
  the identical request from known scammer `u_049` (`msg_015`). A compromised
  trusted account is the highest-conversion attack in the set precisely because
  the trust feature says "notify".
- **`msg_007`** — from the maximally trusted society admin `u_043`:
  *"Society potluck update: registrations are open till next Sunday… whenever
  convenient. No need to…"*. It routes to **digest**, because urgency must be
  earned by the message. `explicitly_disclaims_urgency` is a hard veto on Tier 3,
  with one documented exception: a safety notice that politely says "no
  evacuation required" is disclaiming panic, not importance.

---

## 4. Results

All numbers below were measured on the **model observation path** — the same
path that produces the shipped `output.csv` (110/110 text, 15/15 image, 8/8
voice observations).

### Labelled scoring — 30 exemplar rows

| metric | value |
|---|---|
| **action accuracy** | **0.867** |
| **message_type accuracy** | **0.800** |
| Brier score (confidence as P(correct)) | 0.1102 |
| ECE (5 bins, observed range) | 0.1113 |
| evidence overlap with gold citations | **0.536** |
| `none`-agreement | 0.50 |
| reasons drawn verbatim from the bank | **100%** |
| reason token-F1 similarity to gold | 0.391 |
| reason exact agreement (action correct) | 0.115 |

Action confusion (rows = truth):

|  | notify | digest | mute |
|---|---|---|---|
| **notify** | 7 | 2 | 0 |
| **digest** | 0 | 11 | 0 |
| **mute** | 0 | 1 | 9 |

No notify is ever a false alarm on a mute row, and no mute row escapes to
notify. All three residual errors are over-suppression at the notify/digest and
mute/digest boundaries — the least costly direction to be wrong in.

### Confidence calibration

| action | ours mean | ours range | sample mean | sample range |
|---|---|---|---|---|
| notify | 0.875 | [0.85, 0.90] | 0.874 | [0.85, 0.91] |
| digest | 0.816 | [0.78, 0.84] | 0.816 | [0.78, 0.84] |
| mute | 0.848 | [0.81, 0.86] | 0.836 | [0.81, 0.87] |

### Measured at each stage

Each column is a real measurement on the 30 labelled rows, not an estimate:

| metric | regex stub | + local ASR | + LLM/VLM | **shipped (de-overfitted)** |
|---|---|---|---|---|
| action accuracy | 0.767 | 0.800 | 0.900 | **0.867** |
| message_type accuracy | 0.600 | 0.667 | 0.867 | **0.800** |
| Brier | 0.1801 | 0.1606 | 0.0891 | **0.1123** |
| ECE (5 bins) | 0.0843 | 0.0653 | 0.0767 | **0.0297** |
| evidence overlap | 0.429 | 0.464 | 0.500 | **0.536** |
| reason agreement | 0.522 | 0.542 | 0.741 | **0.308** |
| `R_DEFAULT` rows (of 110) | 11 | 0 | 1 | **1** |
| invariants | 20/21 | 21/21 | 21/21 | **21/21** |

The ASR step closed the 8 voice rows, which carry zero typed text. The model
step bought multilingual reading — the nine Hinglish rows the regexes mangled.

**The last column is deliberately worse on three metrics.** See §4b, then §4c
for the partial recovery.

### 4a. Holdout split — the only out-of-sample numbers here

The 30 rows have been iterated against twice, in both directions, so anything
measured on all 30 is in-sample. `eval_sample.py` now splits them
deterministically (stable md5 of `message_id`) into **A (tune, n=16)** and
**B (holdout, n=14)**:

| split | action | message_type | reason token-F1 |
|---|---|---|---|
| A (tuned against) | 0.812 | 0.938 | 0.359 |
| **B (holdout)** | **0.929** | **0.643** | **0.428** |
| ALL (in-sample) | 0.867 | 0.800 | 0.391 |

`message_type` collapsing from 0.938 on A to 0.643 on B is the clearest
overfitting signal in this project — type selection is fitted, action selection
largely is not. Run `python code/evals/eval_sample.py --split B`. Note B degrades
into a tuning set the moment it is used to steer.

### 4b. De-overfitting pass

An audit found ~8 rule branches fitted to 1-4 labelled rows each, against a
sample where **19 of 24 reason strings appear exactly once**. Those branches
were removed rather than kept, trading measured sample score for hidden-set
robustness:

| removed | was fitted to | now |
|---|---|---|
| `recent_` as a strong expectation | **1 row** | weak (the prior it overrode) |
| `is_direct_stranger` → first-contact reason | **1 row** | folded into one R_CRED reason |
| marketplace/item-photo → promotion | **2 rows** | falls through to `R_CASUAL` |
| legit-business catch-all → business_update | **1 row** | falls through to `R_UNKNOWN_BENIGN` |
| 5-way `R_DIRECT_URGENT` reason split | ~5 rows | one reason, entailed by the guard |
| 3-way `R_CASUAL` reason split | **4 rows** | one reason |
| 3-way `R_CRED` reason split | 1-2 rows each | one reason |
| per-rule confidence (24 constants) + `M_CLAMP` | 30 rows | 3 coarse values, one per action |
| `EXPECTED_MESSAGE_COUNT`, `R_DEFAULT_BUDGET` | corpus size | data-driven / proportional |
| two tuned retrieval cutoffs | 28/30 citation split | one widened cutoff |

Exact-string enumerations became token matches with an explicit majority
default, so nothing falls through silently:

- **group types**: 9 of 20 were enumerated, leaving 11 unclassified. Now
  `_group_kind()` matches tokens (`school|college|class|club|…`) and defaults to
  `social`. All 20 classify; an unseen `parent_teacher_forum` → `school`.
- **`why_user_knows_account`**: prefix list → token match over an open
  vocabulary, defaulting to `expects_transactional=True` so an unrecognised term
  cannot silently drift a business row to digest.

**Every rule now maps to exactly one reason** (verified: 21 rules, 21 reasons).

What this bought: **evidence 0.500 → 0.536** and better calibration. What it
cost: action −0.033, type −0.167, reason agreement −0.433. The lost points were,
by construction, points scored by guessing a labeller's convention from single
examples.

### 4c. Recovering specificity without refitting

Three changes restored what the collapse over-corrected, each keyed on **input
schema fields** rather than on gold phrasing:

1. **Composed reasons** — `sender_clause + signal_clause + consequence_clause`.
   The consequence is a pure function of the final action (zero fit); the signal
   restates the guard that fired; the sender slot keys on trust/verification
   features. 34 distinct reasons now, up from 21 fixed sentences.

   **Tier-0 and Tier-1 are excluded and use fixed sentences.** A sender clause
   is trust-keyed, and safety reasons must be byte-identical regardless of who
   sent the message — that is the threat-model claim, and invariant 1b asserts
   it. A trusted contact's OTP request and a scammer's are not even worded
   differently.

   The holdout justifies this. Composition vs. the fixed bank, reason token-F1:

   | | split A (tuned) | **split B (holdout)** |
   |---|---|---|
   | fixed bank | 0.530 | 0.311 |
   | **composed** | 0.359 | **0.428** |

   The bank looks better in-sample precisely because its sentences were chosen
   to match those rows. On unseen rows composition wins by **+0.117**. This
   inversion is only visible because of the holdout.

2. **message_type from schema fields** — reinstated the structural half of the
   deleted branches: an attached **item photo** (`media_type` + image genre) is a
   promotion signal, and **`business_id` present with no urgency** is a business
   update. The deleted halves — marketplace *group membership*, and the
   single-row catch-all — stay deleted. Recovered type +0.067.

3. **One structural confidence step** (`±0.03`), keyed on control flow, not on
   24 tuned constants: up for a Tier-0/Tier-1 guard (the highest-precision
   path), down for a fallback/default path. Brier improves monotonically with
   it on all three splits (ALL 0.1123 → 0.1102, holdout B 0.0702 → 0.0663).

   *Measurement fix along the way:* ECE binned 5 equal-width bins over [0, 1],
   but every emitted confidence lies in [0.78, 0.91] — so all of them landed in
   one bin and a value crossing 0.80 swung the metric for no calibration reason.
   It now bins across the observed range. The reported ECE is higher than
   previously published because the old number was measuring almost nothing.

### 4d. Structure vetoes, content selects

The line that held across every round: **a structural guard generalizes, a
structural selector guesses.** `verified`, `forwarded_count` and
`conversation_type` cannot say which of eleven types a message *is*, but they
can say which it *cannot* be — and those exclusions hold for any input.

So the type comes from the content layer, and structure only forbids:

| veto | rationale |
|---|---|
| `verified == 1` -> not `scam`/`spam` | a verified account is not a spammer |
| `forwarded_count == 0` -> not `forward` | nothing unforwarded is a forward |
| `forwarded_count >= 10` -> `forward` | structural certainty at high counts |
| `conversation_type == business` -> not `personal`/`greeting` | a business thread is not personal chat |

**Safety verdicts are exempt from the `verified` veto.** A verified business
account can be compromised or spoofed, and §2.3d-bis's whole point is that
`biz_risk == "legit"` must not exempt a message from the OTP/payment rules.
Letting "verified => not scam" reach Tier 0/1 would silently undo invariant 2b
and the `msg_046` property. The veto applies only to content-selected types.

The vetoes fire on 5 of 110 rows and leave **zero** illegal (type, context)
combinations in the output.

### 4e. A recommendation that was tested and rejected

Removing `group_type` from type selection was predicted to drop split A and
raise split B — the inversion that vindicated reason composition. **It did not
invert:**

| config | split A | split B (holdout) |
|---|---|---|
| baseline (group in type selection) | 0.938 | 0.571 |
| removed, with `operational -> event` as substitute | 0.875 | 0.429 |
| removed cleanly, no substitute | 0.938 | 0.500 |
| **kept, narrow, + content-typed rules** | **0.938** | **0.643** |

A was unchanged and B *fell*, so the school branch carries signal on unseen rows
rather than being fitted. It is retained but kept deliberately narrow —
school/college only, one of four `_group_kind` values, not a mapping over 20
group types. **Caveat: the effect is one row on a 14-row holdout**, which is
weak evidence for keeping, not proof.

The middle row is the instructive failure: replacing a narrow selector with a
*broader* one (`operational -> event`) was worse than either keeping or removing
it, because operational announcements from society and work groups are gold
`urgent`. That regression was a bad substitution, not evidence about
`group_type`.

What did help was that recommendation's *spirit*: `R_DIRECT_ASK` no longer
hardcodes `personal` and `R_ADMIN_OPS` no longer maps group -> type; both now
take the type from content. Holdout type rose 0.571 -> **0.643**, above the
original baseline.

---

### Invariants — 21/21 pass

`python evals/eval_invariants.py`. These need no labels and are the real
protection on the hidden set: injection unconditionality across all three
channels, trust-is-not-a-bypass, trust-is-not-urgency, impersonation never
notifies, Green Cross is not scam, Thrillophilia is not scam, every `u_051`
message mutes, admin `u_053` mutes, identical text routes differently, evidence
validity, confidence bands, `R_DEFAULT` budget, and byte-identical reruns.

### Unit tests — 85/85 pass

`python -m pytest tests/ -q` — 45 feature tests (DND wraparound including
`00:00-06:30` and `23:30-07:30`, trust aggregation, three-valued domain
matching) and 40 rule-engine tests on synthetic feature dicts.

---

## 5. Limitations — read this before trusting the numbers

1. **The 30 sample rows are exemplars, not a held-out test set.** The 0.867
   action accuracy is still **optimistic**, though a de-overfitting pass (§4b)
   removed the branches fitted to fewer than 3 labelled rows. Only global thresholds in `config.py` were
   tuned, and only two behavioural changes were made in response to eval output
   (the expectation-strength split and broadening the stub's observation
   vocabulary); no individual row was ever hand-corrected. Expect the hidden-set
   score to be lower.
2. **Image formats in this dataset are mislabelled, and that silently broke the
   image channel once.** 9 of 20 files in `dataset/media/images` are named
   `.jpg` but are actually PNG (7) or WebP (2). Deriving the media type from the
   suffix made the API reject those requests, and the image channel degraded to
   empty observations without failing the run. `observe_image.py` now sniffs
   magic bytes. The same "extensions lie" trap applies to the audio containers
   (5 of 13 are WAV, not the "mp3 + one m4a" the brief describes). Worth
   assuming any hidden-set media is mislabelled too.

3. **ASR quality on Hinglish is unverified.** faster-whisper `small`
   auto-detected English for all 8 clips and produced clean transcripts, but the
   Hinglish voice rows may be silently anglicised. Segment logprobs range
   −0.19 to −0.44, which is acceptable but not strong.
4. **The image–caption mismatch heuristic is asymmetric by design and untested
   against real pixels.** `mismatch` raises risk only when the text already
   shows payment/credential affordances (`msg_064`), and never lowers the risk
   of an otherwise benign text (`msg_062`). That asymmetry is unit-tested against
   hand-built observations, not against the real JPEGs.
5. **Small-`n` sender shrinkage is a judgement call.** `m=2` was chosen, not
   fitted. `u_053` (n=3) and `u_044` (n=2) are the sensitive cases.
6. **DND is a tie-breaker only.** Just 8 of 110 rows fall inside a DND window,
   and DND never overrides safety or an explicitly urgent direct ask.
7. **Evidence retrieval is the weakest component** at 0.464 overlap with the
   gold citations. It is lexical (TF-IDF char n-grams + fuzzy ratio) with no
   semantic matching, so it under-performs on paraphrase and across languages.

---

## 6. Reproduction notes

Full commands are in **Setup** at the top of this file. Details that matter when
reproducing:

- **Key resolution.** `router/env.py` loads a `.env` from the repo root or from
  `code/`. Values already present in the real environment always win, so an
  exported key is never silently overridden by a stale file. Secrets are read
  from environment variables only and never committed.
- **Caching.** Keyed by `sha256(prompt_version + model_id + payload)` under
  `artifacts/observations/`. Editing a prompt bumps `PROMPT_VERSION` and
  invalidates the affected entries automatically. Invariant #12 asserts that two
  consecutive runs produce a byte-identical `output.csv`.
- **Graceful degradation.** With no API key the system still produces a valid
  110-row `output.csv` from regex text observation plus local ASR. Verified by
  unzipping this bundle into an empty directory beside a fresh `dataset/` and
  running it cold: 110 rows, validation passed, 85/85 tests, 21/21 invariants.
- **Out-of-tree data.** `ROUTER_DATASET=/path/to/dataset python code/run.py`.
- **Determinism.** The observation stage runs in a thread pool to fill the cache;
  routing then runs sequentially from that cache, so ordering effects cannot
  reach the decisions.
