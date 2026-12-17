# Selective streaming memory

The selective adapter completed some longer counterfactual pairs that its always-write control missed. It remained sensitive to the training seed and to how records were worded. The explicit signed-record parser solved every pair.

## Protocol

Every episode has one independent host call per event. The frozen host contributes its last-block activation for that event. The adapter receives neither the rendered text nor a write flag. It learns from supervised address, status and direction labels during training. At inference, it stores the decoded direction in one of three FP32 slots when the gate accepts a record. A draft leaves the slots unchanged when the gate rejects it. The caller supplies the queried address at recall time.

The training set contains 120 pairs with 8 events per episode. The held-out set contains 48 pairs with different event templates and the same three addresses. Only the direction in the latest signed record for the queried address differs between halves. The 20-event stress set extends each held-out pair with 12 common events, including signed writes to other addresses and drafts for the queried address. A complete pair requires both directions to be right.

Each host trains independently for 240 AdamW steps per arm and seed. The always-write arm has the same parameter count, initial weights, batches, and supervision as the selective arm. Its state ignores the gate. The forced-write ablation disables the gate on the already trained selective weights. The GRU receives the same normalized activation encoder and decoder supervision, with a larger recurrent core and a 32-byte state compared with 12 bytes for the slots. The explicit parser reads the rendered status, key, and direction tokens from each event.

## Complete pairs out of 48

Scores list seeds 7, 17 and 37 in that order.

| Host | Arm | Held-out, 8 events | Stress, 20 events |
| --- | --- | ---: | ---: |
| SmolLM2 | Selective | 20 / 0 / 3 | 11 / 0 / 0 |
| SmolLM2 | Matched always-write | 2 / 0 / 9 | 0 / 0 / 0 |
| SmolLM2 | GRU | 6 / 2 / 7 | 0 / 0 / 0 |
| SmolLM2 | Selective with gate disabled | 14 / 0 / 3 | 0 / 0 / 0 |
| Qwen | Selective | 8 / 17 / 19 | 3 / 4 / 3 |
| Qwen | Matched always-write | 8 / 14 / 3 | 0 / 0 / 0 |
| Qwen | GRU | 8 / 7 / 14 | 0 / 1 / 0 |
| Qwen | Selective with gate disabled | 5 / 12 / 14 | 0 / 0 / 0 |
| Both | Explicit signed parser | 48 | 48 |
| Both | Explicit parser that writes drafts | 27 | 0 |
| Both | Short-context host | 0 | 0 |

Training recall for the selective arm was 236–240 of 240 episodes. Under held-out phrasing, the same arm decoded 418–518 of 768 event directions and rejected 102–138 of 192 drafts across the six runs. These errors leave room for a better event decoder as well as a better retention policy. The seeds reuse the same episodes, and the stress set extends those episodes, so the reported comparisons share test inputs. This experiment covers three known addresses and synthetic records with visible status words.

## Host integration and replay

The benchmark maps the recalled bit to a fixed calibrated residual in the existing last-block hook. Across both hosts it exercised all 12 query/bit combinations, matched the cached logits within a maximum absolute error of 0.00000763, and recovered exact original logits after removing the hook. Live forced choices matched the recalled bits. Host tensor digests matched the original SONAMIX package and stayed identical before and after training. The reported recall scores use the memory bits before the hook applies the residual.

The [receipt](write-ignore/report.json) includes checkpoint hashes for all 18 trials, paired decisions, decoder counts, runtime versions, episode digests, and streaming checks. Offline checkpoint replay reproduced the decisions and counts on both hosts. A second training run under the recorded Windows CPU configuration reproduced the receipt and all 18 checkpoints byte-for-byte.

```sh
python summarize.py write-ignore/report.json
python write_ignore.py --replay write-ignore --model-dir PATH
python write_ignore.py --trace write-ignore --host smol --split stress --pair 1 --model-dir PATH
python write_ignore.py --out replay-write-ignore --model-dir PATH
```
