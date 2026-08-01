# Message Notification Router

**HackerRank Orchestrate — August 2026**

Routes every message in `dataset/messages.csv` to `notify`, `digest`, or `mute`,
with a message type, a reason, a calibrated confidence, and evidence drawn from
the recipient's own history.

> The starter `README.md` is unchanged and still describes the challenge. This
> file documents the solution.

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
| **1** | `R_CRED` | requests OTP **or** card/PIN **or** image depicts a credential request | mute / scam | 11 | `msg_091` |
| 3 | `R_IMPERSONATE` | `biz_risk == impersonation` | mute / scam | 5 | `msg_052` |
| 4 | `R_PAYPRESS` | payment demand **and** threat/scarcity **and** a payment rail | mute / scam | 3 | `msg_048` |
| 5 | `R_LOTTERY` | prize claim **and** (url or fee) | mute / scam | 0 | — |
| 6 | `R_FAKESUPPORT` | lock threat **and** claimed brand **and** (fee or url or scarcity) | mute / scam | 0 | — |
| **7** | `R_CHAIN` | chain-forward request, or fwd ≥5 with a blessing | mute / forward\|greeting | 9 | `msg_040` |
| 8 | `R_OPTOUT` | promotional **and** (opted out or dismissed ≥5 & opened ≤2) | mute / promotion | 6 | `msg_014` |
| 9 | `R_REPEAT` | ≥2 near-duplicates in this user's history, ≥60% dismissed | mute / content type | 0 | — |
| 10 | `R_LOWTRUST_PUSH` | untrusted/low-value sender **and** a promotional affordance | mute / spam\|promotion | 4 | `msg_020` |
| **11** | `R_DIRECT_URGENT` | direct ask of this user **and** same-day/tomorrow **and** trusted/mixed | notify / urgent | 2 | `msg_056` |
| 12 | `R_ADMIN_OPS` | trusted admin **and** operational **and** same-day | notify / urgent\|event | 14 | `msg_005` |
| 13 | `R_SAFETY` | safety/emergency **and** trusted/mixed | notify / urgent | 2 | `msg_042` |
| 14 | `R_WORK` | work context **and** action requested **and** a deadline | notify / urgent | 2 | `msg_106` |
| 15 | `R_CLOSE_URGENT` | close contact **and** short direct urgent ask | notify / urgent | 3 | `msg_104` |
| 16 | `R_BIZ_EXPECTED` | legit business **and** status update **and** **strong** expectation | notify / business_update\|event | 2 | `msg_003` |
| 17 | `R_DIRECT_ASK` | direct ask of this user, no deadline | notify / personal | 2 | `msg_002` |
| **18** | `R_BIZ_ROUTINE` | legit business, nothing pressing | digest / business_update | 7 | `msg_023` |
| 19 | `R_PROMO_OPTIN` | promotional into a live relationship | digest / promotion | 5 | `msg_030` |
| 20 | `R_GROUP_INFO` | operational without same-day urgency | digest / event | 9 | `msg_099` |
| 21 | `R_GREETING` | greeting, low forward count | digest / greeting | 1 | `msg_033` |
| 22 | `R_CASUAL` | casual social chat | digest / personal | 7 | `msg_009` |
| 23 | `R_UNKNOWN_BENIGN` | unfamiliar sender, no risk affordances | digest / unknown | 11 | `msg_090` |
| 24 | `R_DEFAULT` | nothing matched | digest / unknown | **0** | — |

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

**Post-decision modifiers**, in order: `M_MUTED_GROUP` → `M_DND` → `M_LOAD` →
`M_CLAMP` (clamp into the action band, round to 2 dp). None of them may run
against a Tier-0 or Tier-1 decision.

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

Verbatim headline numbers from [`evals/report.md`](evals/report.md).

### Labelled scoring — 30 exemplar rows

| metric | value |
|---|---|
| **action accuracy** | **0.800** |
| **message_type accuracy** | **0.667** |
| Brier score (confidence as P(correct)) | 0.1606 |
| ECE (5 bins) | 0.0653 |
| evidence overlap with gold citations | 0.464 |
| `none`-agreement | 0.50 |
| reasons drawn verbatim from the bank | **100%** |
| reason agreement where action is correct | 0.542 |

Action confusion (rows = truth):

|  | notify | digest | mute |
|---|---|---|---|
| **notify** | 6 | 3 | 0 |
| **digest** | 0 | 10 | 1 |
| **mute** | 0 | 2 | 8 |

No notify is ever a false alarm on a mute row, and no mute row escapes to
notify — the errors are concentrated in the notify/digest boundary, which is the
least costly place for them.

### Confidence calibration

| action | ours mean | ours range | sample mean | sample range |
|---|---|---|---|---|
| notify | 0.875 | [0.85, 0.90] | 0.874 | [0.85, 0.91] |
| digest | 0.816 | [0.78, 0.84] | 0.816 | [0.78, 0.84] |
| mute | 0.848 | [0.81, 0.86] | 0.836 | [0.81, 0.87] |

### Measured lift from the ASR channel

The 8 voice notes carry zero typed text, so before transcription they were
unroutable:

| metric | text-only stub | + local ASR |
|---|---|---|
| action accuracy | 0.767 | **0.800** |
| message_type accuracy | 0.600 | **0.667** |
| Brier | 0.1801 | **0.1606** |
| ECE | 0.0843 | **0.0653** |
| evidence overlap | 0.429 | **0.464** |
| `R_DEFAULT` rows | 11 | **0** |
| invariants | 20/21 | **21/21** |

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

1. **The 30 sample rows are exemplars, not a held-out test set.** The 0.800
   action accuracy is **optimistic**. Only global thresholds in `config.py` were
   tuned, and only two behavioural changes were made in response to eval output
   (the expectation-strength split and broadening the stub's observation
   vocabulary); no individual row was ever hand-corrected. Expect the hidden-set
   score to be lower.
2. **The text and image channels are currently running on regexes, not the
   model.** `ANTHROPIC_API_KEY` was not configured in this environment, so the
   LLM/VLM observers are written, wired, and cached but **have never executed**.
   All reported numbers are from the regex-stub text path plus real local ASR.
   The 15 image rows contribute no OCR at all today.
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

## 6. Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Route all 110 messages -> dataset/output.csv (validates its own output).
# Uses local ASR for voice; uses the Claude API for text/image if a key is set.
.venv/bin/python run.py

# Fully offline path — regexes only, no ASR, no network:
.venv/bin/python run.py --stub-observations

# Optional flags
.venv/bin/python run.py --no-cache      # force re-observation
.venv/bin/python run.py --limit 10      # smoke test, does not write output.csv
.venv/bin/python run.py --no-media      # text channel only

# Evaluation
.venv/bin/python evals/eval_sample.py       # labelled scoring vs the 30 exemplars
.venv/bin/python evals/eval_invariants.py   # 21 label-free behaviour tests
.venv/bin/python evals/eval_report.py       # writes evals/report.md
.venv/bin/python -m pytest tests/ -q        # 85 unit tests
```

To enable the LLM/VLM observation channels:

```bash
export ANTHROPIC_API_KEY=...    # read from the environment only, never committed
.venv/bin/python run.py
```

A cold run costs ≤110 text calls + 15 image calls (a few dollars at Opus 5
pricing with `effort: "medium"`). Every call is cached under
`artifacts/observations/`, keyed by
`sha256(prompt_version + model_id + payload)`, so **every rerun is free and
byte-identical** — which is what invariant #12 asserts.

`python code/main.py` is an equivalent entry point (AGENTS.md §6.4).
