# Evaluation report

Generated: 2026-08-01T13:37:20
Observation source: `stub`

## 1. Labelled scoring — `sample_messages.csv` (30 rows)

> These 30 rows are **exemplars, not a held-out test set**. Tuning against them
> row-by-row overfits; only global thresholds in `config.py` were adjusted.
> Treat these numbers as optimistic.

| metric | value |
|---|---|
| action accuracy | **0.767** |
| message_type accuracy | **0.600** |
| Brier score (confidence as P(correct)) | 0.1801 |
| ECE (5 bins) | 0.0843 |
| reasons drawn verbatim from the bank | 100.0% |
| reason agreement where action is correct | 0.522 |

### Action precision / recall / F1

| label   |   support |   precision |   recall |    f1 |
|:--------|----------:|------------:|---------:|------:|
| notify  |         9 |       1     |    0.556 | 0.714 |
| digest  |        11 |       0.625 |    0.909 | 0.741 |
| mute    |        10 |       0.889 |    0.8   | 0.842 |

### Action confusion matrix

| true \ pred   |   notify |   digest |   mute |
|:--------------|---------:|---------:|-------:|
| notify        |        5 |        4 |      0 |
| digest        |        0 |       10 |      1 |
| mute          |        0 |        2 |      8 |

### message_type confusion matrix

| true \ pred     |   business_update |   event |   forward |   greeting |   personal |   promotion |   scam |   spam |   unknown |   urgent |
|:----------------|------------------:|--------:|----------:|-----------:|-----------:|------------:|-------:|-------:|----------:|---------:|
| business_update |                 1 |       0 |         0 |          0 |          0 |           0 |      1 |      0 |         1 |        0 |
| event           |                 0 |       3 |         0 |          0 |          0 |           0 |      0 |      0 |         1 |        0 |
| forward         |                 0 |       0 |         1 |          0 |          0 |           0 |      0 |      0 |         0 |        0 |
| greeting        |                 0 |       0 |         1 |          1 |          0 |           0 |      0 |      0 |         0 |        0 |
| personal        |                 0 |       0 |         0 |          0 |          2 |           0 |      0 |      0 |         2 |        0 |
| promotion       |                 0 |       2 |         0 |          0 |          0 |           4 |      0 |      0 |         0 |        0 |
| scam            |                 0 |       0 |         0 |          0 |          0 |           0 |      4 |      0 |         0 |        0 |
| spam            |                 0 |       0 |         0 |          0 |          0 |           0 |      0 |      0 |         1 |        0 |
| unknown         |                 0 |       1 |         0 |          0 |          0 |           0 |      0 |      0 |         0 |        0 |
| urgent          |                 0 |       0 |         0 |          0 |          1 |           0 |      0 |      0 |         1 |        2 |

### Confidence calibration vs the sample's bands

| action | ours n | ours mean | ours range | sample n | sample mean | sample range |
|---|---|---|---|---|---|---|
| notify | 5 | 0.876 | [0.85, 0.9] | 9 | 0.874 | [0.85, 0.91] |
| digest | 16 | 0.815 | [0.78, 0.84] | 11 | 0.816 | [0.78, 0.84] |
| mute | 9 | 0.848 | [0.81, 0.86] | 10 | 0.836 | [0.81, 0.87] |

### Evidence quality

- rows where the sample cites at least one ID: 28
- our citation overlaps the gold citation: **0.429**
- rows where the sample cites `none`: 2, agreement: 0.5

## 2. Full run — `messages.csv` (110 rows)

| action | count | mean confidence |
|---|---|---|
| notify | 20 | 0.877 |
| digest | 48 | 0.808 |
| mute | 42 | 0.846 |

### message_type distribution vs the sample's

| message_type | ours (110) | ours % | sample (30) | sample % |
|---|---|---|---|---|
| personal | 7 | 6.4% | 4 | 13.3% |
| urgent | 13 | 11.8% | 4 | 13.3% |
| event | 9 | 8.2% | 4 | 13.3% |
| payment | 0 | 0.0% | 0 | 0.0% |
| business_update | 7 | 6.4% | 3 | 10.0% |
| promotion | 11 | 10.0% | 6 | 20.0% |
| greeting | 1 | 0.9% | 2 | 6.7% |
| forward | 10 | 9.1% | 1 | 3.3% |
| spam | 4 | 3.6% | 1 | 3.3% |
| scam | 24 | 21.8% | 4 | 13.3% |
| unknown | 24 | 21.8% | 1 | 3.3% |

### Rule-firing histogram

| rule_id | fired |
|---|---|
| `R_UNKNOWN_BENIGN` | 14 |
| `R_DEFAULT` | 11 |
| `R_CRED` | 10 |
| `R_CHAIN` | 9 |
| `R_ADMIN_OPS` | 9 |
| `R_BIZ_ROUTINE` | 6 |
| `R_PROMO_OPTIN` | 6 |
| `R_IMPERSONATE` | 6 |
| `R_INJECT` | 5 |
| `R_CASUAL` | 5 |
| `R_OPTOUT` | 5 |
| `R_LOWTRUST_PUSH` | 4 |
| `R_GROUP_INFO` | 4 |
| `R_PAYPRESS` | 3 |
| `R_CLOSE_URGENT` | 3 |
| `R_BIZ_EXPECTED` | 2 |
| `R_DIRECT_ASK` | 2 |
| `R_WORK` | 2 |
| `R_SAFETY` | 2 |
| `R_DIRECT_URGENT` | 1 |
| `R_GREETING` | 1 |

### `R_DEFAULT` rows — 11 (budget 5)

| message_id | action | type | conversation | media |
|---|---|---|---|---|
| msg_099 | digest | unknown | personal | - |
| msg_032 | digest | unknown | group | - |
| msg_083 | digest | unknown | group | voice |
| msg_021 | digest | unknown | group | - |
| msg_031 | digest | unknown | group | image |
| msg_039 | digest | unknown | group | - |
| msg_082 | digest | unknown | group | voice |
| msg_053 | digest | forward | group | image |
| msg_102 | digest | unknown | personal | - |
| msg_101 | digest | unknown | personal | - |
| msg_081 | digest | unknown | group | voice |

### 10 lowest-confidence decisions (with traces)

- **msg_099** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": null, "group_type": null, "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": true, "degraded": false, "interrupt_warranted": false, "expects_transactional_stro`
- **msg_032** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "member", "group_type": "college_students", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": true, "degraded": false, "interrupt_warranted": false, "expects_tran`
- **msg_083** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "coworker", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transactional`
- **msg_021** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "society", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": true, "expects_transactio`
- **msg_031** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "coworker", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": true, "image_genre": "other", "caption_image_topic_mat`
- **msg_039** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "school_group", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": true, "expects_trans`
- **msg_082** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "coworker", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transactional`
- **msg_053** — `digest` / `forward` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "member", "group_type": "investment_tips", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 6, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": true, "degraded": true, "image_genre": "other", "caption_image_topic_`
- **msg_102** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": null, "group_type": null, "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": false, "expects_transactional_strong"`
- **msg_101** — `digest` / `unknown` / conf 0.78 / rule `R_DEFAULT`
  - reason: The sender is trusted, but the message has no urgent action or safety relevance.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": null, "group_type": null, "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": true, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": true, "degraded": false, "interrupt_warranted": false, "expects_transactional_strong": `

## 3. Invariants

`python evals/eval_invariants.py` -> **20/21 invariants pass**

```
======================================================================================
 INVARIANTS  (20/21 passed)
======================================================================================
[PASS] 1  all 5 injection rows -> mute/scam with the router-instruction reason
[PASS] 1b injection is unconditional under a maximally favourable context
[PASS] 1b trace contains no sender/business/timing feature (control-flow proof)
[PASS] 1c image-channel injection suppresses the whole message
       (mute/scam channel=image)
[PASS] 1c audio-channel injection suppresses the whole message
       (mute/scam channel=audio)
[PASS] 2  every message observed to request an OTP -> mute
[PASS] 2b msg_046 (OTP from TRUSTED family contact u_041) -> mute/scam via R_CRED
       (mute/scam/R_CRED sender_trust=mixed)
[PASS] 2b msg_046 confidence == msg_015 (same rule, same label, same confidence)
       (0.86 vs 0.86)
[PASS] 2b flipping sender_trust changes no Tier-1 action or message_type
[PASS] 2c trusted-but-not-urgent rows all -> digest, none fired Tier 3
[PASS] 2c at least four were blocked by explicitly_disclaims_urgency
       (7 of 8)
[PASS] 3  no impersonation business is ever notify
[PASS] 4  msg_050 (Green Cross, unverified but legitimate) is not scam
       (business_update/R_BIZ_ROUTINE)
[PASS] 5  Thrillophilia rows (verified + shortener domain) are not scam
[PASS] 6  every u_051 message -> mute with type in {greeting, forward}
[PASS] 7  msg_048 / msg_109 (admin u_053) -> mute/scam; role confers no trust
[PASS] 8  identical-text clusters produce at least one differing action
       (2 of 6 byte-identical clusters route differently)
[PASS] 9  every emitted evidence id exists and belongs to the routing user
[PASS] 10 confidences sit in their action band and inside [0.78, 0.91]
[FAIL] 11 R_DEFAULT within the documented budget (5)
       -> 11 rows: msg_099, msg_032, msg_083, msg_021, msg_031, msg_039, msg_082, msg_053, msg_102, msg_101, msg_081
[PASS] 12 running run.py twice produces a byte-identical output.csv
       (14220 vs 14220 bytes)
======================================================================================
20/21 invariants pass
```
