# Evaluation report

Generated: 2026-08-01T23:57:57
Observation source: `stub`

## 1. Labelled scoring — `sample_messages.csv` (30 rows)

> These 30 rows are **exemplars, not a held-out test set**. Tuning against them
> row-by-row overfits; only global thresholds in `config.py` were adjusted.
> Treat these numbers as optimistic.

| metric | value |
|---|---|
| action accuracy | **0.867** |
| message_type accuracy | **0.800** |
| Brier score (confidence as P(correct)) | 0.1102 |
| ECE (5 bins) | 0.1113 |
| reasons drawn verbatim from the bank | 23.3% |
| reason agreement where action is correct | 0.115 |

### Action precision / recall / F1

| label   |   support |   precision |   recall |    f1 |
|:--------|----------:|------------:|---------:|------:|
| notify  |         9 |       1     |    0.778 | 0.875 |
| digest  |        11 |       0.733 |    1     | 0.846 |
| mute    |        10 |       1     |    0.8   | 0.889 |

### Action confusion matrix

| true \ pred   |   notify |   digest |   mute |
|:--------------|---------:|---------:|-------:|
| notify        |        7 |        2 |      0 |
| digest        |        0 |       11 |      0 |
| mute          |        0 |        2 |      8 |

### message_type confusion matrix

| true \ pred     |   business_update |   event |   forward |   greeting |   personal |   promotion |   scam |   spam |   unknown |   urgent |
|:----------------|------------------:|--------:|----------:|-----------:|-----------:|------------:|-------:|-------:|----------:|---------:|
| business_update |                 2 |       0 |         0 |          0 |          0 |           0 |      0 |      0 |         1 |        0 |
| event           |                 1 |       3 |         0 |          0 |          0 |           0 |      0 |      0 |         0 |        0 |
| forward         |                 0 |       0 |         1 |          0 |          0 |           0 |      0 |      0 |         0 |        0 |
| greeting        |                 0 |       0 |         1 |          1 |          0 |           0 |      0 |      0 |         0 |        0 |
| personal        |                 0 |       0 |         0 |          0 |          4 |           0 |      0 |      0 |         0 |        0 |
| promotion       |                 0 |       0 |         0 |          0 |          0 |           6 |      0 |      0 |         0 |        0 |
| scam            |                 0 |       0 |         0 |          0 |          0 |           0 |      3 |      1 |         0 |        0 |
| spam            |                 0 |       0 |         0 |          0 |          0 |           0 |      0 |      0 |         1 |        0 |
| unknown         |                 0 |       0 |         0 |          0 |          1 |           0 |      0 |      0 |         0 |        0 |
| urgent          |                 0 |       0 |         0 |          0 |          0 |           0 |      0 |      0 |         0 |        4 |

### Confidence calibration vs the sample's bands

| action | ours n | ours mean | ours range | sample n | sample mean | sample range |
|---|---|---|---|---|---|---|
| notify | 7 | 0.87 | [0.87, 0.87] | 9 | 0.874 | [0.85, 0.91] |
| digest | 15 | 0.816 | [0.79, 0.82] | 11 | 0.816 | [0.78, 0.84] |
| mute | 8 | 0.851 | [0.84, 0.87] | 10 | 0.836 | [0.81, 0.87] |

### Evidence quality

- rows where the sample cites at least one ID: 28
- our citation overlaps the gold citation: **0.536**
- rows where the sample cites `none`: 2, agreement: 0.5

## 2. Full run — `messages.csv` (110 rows)

| action | count | mean confidence |
|---|---|---|
| notify | 24 | 0.870 |
| digest | 44 | 0.809 |
| mute | 42 | 0.857 |

### message_type distribution vs the sample's

| message_type | ours (110) | ours % | sample (30) | sample % |
|---|---|---|---|---|
| personal | 6 | 5.5% | 4 | 13.3% |
| urgent | 15 | 13.6% | 4 | 13.3% |
| event | 10 | 9.1% | 4 | 13.3% |
| payment | 4 | 3.6% | 0 | 0.0% |
| business_update | 11 | 10.0% | 3 | 10.0% |
| promotion | 10 | 9.1% | 6 | 20.0% |
| greeting | 1 | 0.9% | 2 | 6.7% |
| forward | 9 | 8.2% | 1 | 3.3% |
| spam | 4 | 3.6% | 1 | 3.3% |
| scam | 24 | 21.8% | 4 | 13.3% |
| unknown | 16 | 14.5% | 1 | 3.3% |

### Rule-firing histogram

| rule_id | fired |
|---|---|
| `R_UNKNOWN_BENIGN` | 13 |
| `R_ADMIN_OPS` | 11 |
| `R_CRED` | 10 |
| `R_CHAIN` | 9 |
| `R_BIZ_ROUTINE` | 7 |
| `R_GROUP_INFO` | 7 |
| `R_CASUAL` | 7 |
| `R_IMPERSONATE` | 6 |
| `R_INJECT` | 5 |
| `R_PROMO_OPTIN` | 5 |
| `R_OPTOUT` | 5 |
| `R_CLOSE_URGENT` | 4 |
| `R_LOWTRUST_PUSH` | 4 |
| `R_PAYPRESS` | 3 |
| `R_DEFAULT` | 3 |
| `R_BIZ_EXPECTED` | 2 |
| `R_DIRECT_ASK` | 2 |
| `R_WORK` | 2 |
| `R_DIRECT_URGENT` | 2 |
| `R_SAFETY` | 2 |
| `R_GREETING` | 1 |

### `R_DEFAULT` rows — 3 of 110 (sanity bound 25%)

| message_id | action | type | conversation | media |
|---|---|---|---|---|
| msg_083 | digest | unknown | group | voice |
| msg_082 | digest | unknown | group | voice |
| msg_081 | digest | unknown | group | voice |

### 10 lowest-confidence decisions (with traces)

- **msg_090** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A sender this user has reported or dismissed before sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "untrusted", "biz_risk": "unknown", "role": null, "group_type": null, "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": true, "degraded": false, "interrupt_warranted": false, "expects_transactional_strong`
- **msg_016** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A sender this user has reported or dismissed before sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "untrusted", "biz_risk": "unknown", "role": "member", "group_type": "marketplace", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 2, "in_dnd": true, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": true, "expects_tran`
- **msg_086** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A verified business is sending a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "unknown", "biz_risk": "shortener_promo", "role": null, "group_type": null, "expects_transactional": true, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transactional_s`
- **msg_010** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A verified business is sending a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "unknown", "biz_risk": "legit", "role": null, "group_type": null, "expects_transactional": true, "opted_out": false, "prior_dup_count": 2, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": false, "expects_transactional_strong": f`
- **msg_018** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A sender this user has reported or dismissed before sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "untrusted", "biz_risk": "unknown", "role": "member", "group_type": "marketplace", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 9, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": true, "expects_tra`
- **msg_088** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A known contact sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "mixed", "biz_risk": "unknown", "role": "member", "group_type": "marketplace", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 1, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transaction`
- **msg_083** — `digest` / `unknown` / conf 0.79 / rule `R_DEFAULT`
  - reason: The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "coworker", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transactional`
- **msg_017** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A sender this user has reported or dismissed before sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "untrusted", "biz_risk": "unknown", "role": "member", "group_type": "marketplace", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 1, "action_deadline": "same_day", "explicitly_disclaims_urgency": false, "degraded": false, "interrupt_warranted": true, "expects_tra`
- **msg_087** — `digest` / `unknown` / conf 0.79 / rule `R_UNKNOWN_BENIGN`
  - reason: A sender this user has reported or dismissed before sent a message with no urgency, payment pressure, or safety risk, but it can be read later.
  - trace: `{"sender_trust": "untrusted", "biz_risk": "unknown", "role": "member", "group_type": "real_estate", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 1, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transac`
- **msg_082** — `digest` / `unknown` / conf 0.79 / rule `R_DEFAULT`
  - reason: The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk.
  - trace: `{"sender_trust": "trusted", "biz_risk": "unknown", "role": "admin", "group_type": "coworker", "expects_transactional": false, "opted_out": false, "prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "forwarded_count": 0, "in_dnd": false, "group_muted_by_user": 0, "action_deadline": "none", "explicitly_disclaims_urgency": false, "degraded": true, "interrupt_warranted": false, "expects_transactional`

## 3. Invariants

`python evals/eval_invariants.py` -> **21/21 invariants pass**

```
(invariants evaluated against observation source: model)

======================================================================================
 INVARIANTS  (21/21 passed)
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
       (0.87 vs 0.87)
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
[PASS] 11 R_DEFAULT is not pathological (<= 25% of rows)
       (1/110 = 1%: msg_083)
[PASS] 12 running run.py twice produces a byte-identical output.csv
       (15815 vs 15815 bytes)
======================================================================================
21/21 invariants pass
```
