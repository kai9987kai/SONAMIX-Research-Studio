# SONAMIX Lab: verdict

## What worked
A removable last-block adapter ran on actual pinned SmolLM2 and Qwen hosts. The frozen host tensors hashed identically before and after each run. Live-hook logits agreed with cached scoring within the stated tolerance; removing the hook returned exact original logits on the audited query. The separate explicit one-bit calibration passed both directions on both models. This establishes controllable integration, not general retention.

## Held-out forced-choice accuracy
| Protocol | Host and arm | Correct out of 96 (training seeds 7 / 17 / 37) | Both halves correct out of 48 |
|---|---|---:|---:|
| All events | smol: learned | 48 / 48 / 48 | 0 / 0 / 0 |
| All events | qwen: transferred | 48 / 48 / 48 | 0 / 0 / 0 |
| All events | qwen: frozen_random | 48 / 48 / 48 | 0 / 0 / 0 |
| All events | qwen: fresh_trainable | 48 / 48 / 48 | 0 / 0 / 0 |
| Explicit cue write | smol: learned | 48 / 36 / 48 | 0 / 0 / 0 |
| Explicit cue write | qwen: transferred | 96 / 96 / 96 | 48 / 48 / 48 |
| Explicit cue write | qwen: frozen_random | 73 / 96 / 73 | 25 / 48 / 25 |
| Explicit cue write | qwen: fresh_trainable | 73 / 73 / 96 | 25 / 25 / 48 |
| Normalized cue write | smol: learned | 72 / 96 / 72 | 24 / 48 / 24 |
| Normalized cue write | qwen: transferred | 70 / 70 / 70 | 22 / 22 / 22 |
| Normalized cue write | qwen: frozen_random | 70 / 70 / 70 | 22 / 22 / 22 |
| Normalized cue write | qwen: fresh_trainable | 70 / 70 / 70 | 22 / 22 / 22 |

The shortened-context control scored 48/96 and 0/48 complete pairs throughout. The exact one-bit oracle scored 96/96. The full-context and reinsertion comparisons are in each report because even an unmodified small model can fail at forced-choice prompting.

The **all-events** experiment did not show that the adapter could hold onto the cue while processing distractors. The **explicit-cue** experiment gave Qwen a read/write timing signal and trained new connector weights. Its three transferred runs were better than the control arms on average, but a random frozen core and a fresh trainable adapter each reached the ceiling on one seed. The source module did not generalize in that protocol on SmolLM2, so this is not evidence of a skill already learned on one host moving intact to another.

The normalized SmolLM2 follow-up was above the shortened-context baseline on all three runs when told when to write. It used new held-out cue templates, normalization and a different learning rate. Do not credit a single change, or confuse these results with the harder all-events protocol.

The direction of the cross-host result depends on the protocol and control. A positive comparison in one tiny controlled setup is not enough to claim portable learned memory.

## Scope and next test
Only a binary clue with a small set of synthetic templates was tested. This does not show learning a general memory policy, outperforming an explicit bit, or improving chat quality. The three training seeds use the same test data. The next decisive test is a held-out write-or-ignore stream with several clues and a simple explicit memory control. Report activation-based cue decoding and training-set fit separately before scaling.
