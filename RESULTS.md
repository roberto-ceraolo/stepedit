# Results: does a better geometric reward train a better editor?

Run on 25 and 26 December 2026. Model: Qwen3.5-4B with a LoRA adapter.

**Short answer.** Slightly, and not proven. From the same start, GRPO with the face-level reward
(`faces`) ended 1.2 points above GRPO with volume IoU on `eval` and 1.7 on `transfer`. The sign is the
same for both seeds, but two seeds are an indication, not proof. Both rewards improved the model by
10 to 13 points, and neither reached plain SFT on all the data. A later SFT on four times the data is the best model here
(see the follow-up), and a frontier model solves nearly every task without training.

## Scores

`success` is the share of exact edits. `preserved` is the share of faces that should not change and
did not, over attempts with valid code. 8 attempts per task at temperature 0.8; greedy is one attempt.
In brackets, 95% intervals from a bootstrap over tasks. GRPO rows pool seeds 0 and 1.

**`eval`** (200 tasks, same families as training, new seeds)

| model | success % | preserved % | valid code % | greedy success % |
|---|---|---|---|---|
| base | 3.2 [1.6, 5.1] | 81.8 [79.4, 84.1] | 75.7 | 5.5 |
| **SFT, 250 steps** | **78.1 [72.8, 83.2]** | 98.4 [97.7, 99.0] | 96.4 | **81.5** |
| SFT, step 40 (start of RL) | 51.0 [44.8, 57.5] | 96.0 [94.8, 97.0] | 91.6 | 55.5 |
| start + GRPO `faces` | 62.0 [55.5, 68.5] | 96.8 [95.8, 97.8] | 93.7 | 64.5 |
| start + GRPO `iou` | 60.8 [54.4, 67.2] | 96.6 [95.6, 97.6] | 96.1 | 61.5 |

**`transfer`** (199 tasks, flanges, a family never trained on)

| model | success % | preserved % | valid code % | greedy success % |
|---|---|---|---|---|
| base | 5.2 [3.1, 7.5] | 78.8 [75.8, 81.5] | 77.1 | 4.0 |
| **SFT, 250 steps** | **66.2 [60.2, 72.0]** | 95.1 [92.8, 96.9] | 93.7 | **69.3** |
| SFT, step 40 (start of RL) | 46.1 [40.1, 52.3] | 93.8 [92.2, 95.2] | 89.8 | 50.3 |
| start + GRPO `faces` | 59.4 [53.1, 65.5] | 95.1 [93.5, 96.5] | 93.4 | 62.6 |
| start + GRPO `iou` | 57.6 [51.4, 63.9] | 95.0 [93.4, 96.4] | 93.7 | 59.0 |

By level (1: one edit; 2: rotated part; 3: two edits), success % on `eval`: SFT 94 / 86 / 55,
start 61 / 72 / 21, `faces` 74 / 78 / 33, `iou` 72 / 77 / 33.

## The comparison between rewards

Paired differences in success, in points, on the same tasks:

| `faces` minus `iou` | eval | eval greedy | transfer | transfer greedy |
|---|---|---|---|---|
| seed 0 | +0.9 [-0.8, +2.8] | +2.0 [-1.0, +5.0] | +1.1 [-0.3, +2.4] | +2.0 [+0.0, +4.5] |
| seed 1 | +1.4 [+0.1, +2.7] | +4.0 [+1.5, +7.0] | +2.4 [+0.3, +4.6] | +5.0 [+1.5, +9.0] |
| both | +1.2 [+0.0, +2.5] | +3.0 [+1.0, +5.0] | +1.7 [+0.4, +3.2] | +3.5 [+1.3, +6.0] |

- **These intervals cover the choice of tasks, not of training seeds.** With two seeds the second
  source of variation is unknown, so an interval above zero is not significance. The eight cells
  also share models and tasks: they are not eight confirmations.
- `preserved` does not differ: +0.2 [-0.1, +0.7] on `eval`, +0.1 [-0.3, +0.4] on `transfer`.

| other differences, both seeds | eval | transfer |
|---|---|---|
| `faces` minus start | +11.0 [+7.8, +14.5] | +13.3 [+10.2, +16.5] |
| `iou` minus start | +9.8 [+6.9, +13.0] | +11.5 [+8.6, +14.6] |
| `faces` minus full SFT | -16.1 [-20.5, -11.9] | -6.8 [-11.0, -2.7] |
| `iou` minus full SFT | -17.2 [-21.8, -13.0] | -8.6 [-12.9, -4.4] |
| full SFT minus base | +74.8 [+69.5, +80.0] | +61.1 [+55.2, +66.9] |

The start was weak on purpose, to leave room for RL. RL from the full SFT was not tried, so this
does not say that RL cannot improve the best model.

## Why IoU does better than its absolute values suggest

As an absolute score IoU is nearly blind here: on `eval` the **unchanged** part averages 0.968, and
57% of the starting model's wrong but valid replies score 0.99 or more. As a reward it still works.

- An exact edit has IoU 1, the maximum, so IoU always ranks it first in its group, by construction.
- Between two wrong attempts at the same task that both rewards tell apart, IoU and `faces` agree on
  the better one in 85% of 1,125 pairs (starting model, `eval`).
- GRPO normalises rewards within each group of attempts, which can stretch a gap of 0.001.

This is a plausible explanation, not a tested one. Testing it needs a run without that normalisation.

## Reward hacking

None seen. I read 24 failures with a high reward, 12 per reward, each on a different task. They are
almost all the right edit with an arithmetic slip, typically a solid placed 0.5 to 2.5 mm off or one
cut slightly too short. No reply exploited the scoring. Returning the part unchanged stayed rare.

## The first GRPO round failed, and it matters

The first round used learning rate 2e-5 (seed 0, 300 steps planned). `faces` collapsed: on the first
100 `eval` tasks (4 attempts) success went 48.6% at the start, 58.0% at step 50, 46.8% at step 150 and
8.0% at step 200, with every reply using the same axis. I stopped it at step 200, and `iou` at step 150,
where it still looked healthy. Both at step 150, on all tasks:

| lr 2e-5, step 150 | eval | transfer |
|---|---|---|
| `faces` | 48.9 [42.2, 55.8] | 51.7 [45.0, 58.2] |
| `iou` | 59.0 [52.3, 65.7] | 56.5 [49.7, 63.3] |
| `faces` minus `iou` | -10.1 [-15.1, -5.1] | -4.8 [-10.7, +0.9] |

So in this round the order is **reversed**. It is one seed, and whether `iou` would have collapsed later
is unknown. The likely cause is a rate too high with no KL term (entropy fell to about 0.01). The
second round, reported above, used 5e-6 for both rewards, chosen after seeing the collapse and before
any measurement of the second round. None of its four runs collapsed.

## Follow-up, 26 December: more data, a frontier model, a second turn

**Four times the data beat everything above.** Same SFT recipe on 15,995 tasks (1,000 steps, one seed).
Claude Opus 5.6 got the same prompt, one attempt per task, no tools, default thinking.

| success %, one attempt per task | eval | transfer |
|---|---|---|
| SFT, 4k tasks | 81.5 [76.0, 87.0] | 69.3 [62.8, 75.4] |
| **SFT, 16k tasks** | **95.5 [92.5, 98.0]** | **74.4 [67.8, 80.4]** |
| Claude Opus 5.6, no training | 100 (200 of 200) | 94.5 [91.0, 97.5] |

With 8 attempts at temperature 0.8, 16k minus 4k is +15.8 [+11.8, +19.9] on `eval` (78.1 to 93.9) and
+8.0 [+4.5, +11.7] on `transfer` (66.2 to 74.2). For one attempt on `transfer` it is +5.0 [-0.5, +10.6].

- **A frontier model already solves this benchmark**, so it measures how close a small model gets, not an
  open problem. The 4B nearly closes the gap on families it trained on, and not on a new one.
- 16k tasks means both more data and four times the steps; the two effects were not separated.
- Opus ran through Claude Code with the system prompt replaced, not at a fixed temperature.

**Defect found: the prompt hides a decimal.** The face list rounds to 2 decimals, but some flanges have
coordinates with 3. A plug placed at the rounded position leaves slivers and the edit is not exact. In 15
of 199 `transfer` tasks a needed decimal appears nowhere in the prompt. All 11 Opus failures use a
coordinate off by a rounding. `eval` is not affected. Without those 15 tasks, one attempt gives 73.4
(4k), 79.3 (16k) and 98.4 (Opus). The order of the models in every table above does not change.

**A second turn did not help.** After each first attempt (4 per task) the model got a second turn, either
with the kernel's error or the faces that appeared and disappeared (`feedback`), or with the same request
and no information (`retry`). The target was never shown. No model was trained on two turns.

| success % | first | retry | feedback | feedback - retry |
|---|---|---|---|---|
| 4k, eval | 78.1 | 76.5 | 77.9 | +1.4 [+0.1, +2.9] |
| 4k, transfer | 66.2 | 65.6 | 66.6 | +1.0 [+0.0, +2.1] |
| 16k, eval | 93.5 | 93.1 | 92.0 | -1.1 [-2.4, -0.2] |
| 16k, transfer | 74.1 | 73.4 | 71.5 | -1.9 [-3.5, -0.5] |

The model mostly repeats itself: valid but wrong edits came back unchanged 75 to 92% of the time. This
says that feedback does not work without training for it, not that it cannot work.

**On real parts the frontier model holds up.** 50 edits on parts from the ABC dataset (18 to 75 faces, with
rounds, chamfers and slanted faces): resize, move, delete or chamfer holes, extrude a flat face, remove or
change fillets; 22 tasks combine two edits. The kernel builds each target. Claude Opus 5.6, one attempt, no
tools, solves **47 of 50** (94%, exact 95% interval 83 to 99). All three failures were read:

- one reply gave a second, optional code block and the scorer takes the last one; its first block is exact;
- one task is ambiguous: "the hole" was the wide part of a stepped hole, and the model moved both parts;
- one is a real mistake: fillets removed and a face extruded, with other faces damaged.

**Requests as a designer would write them did not break it either.** For 24 of these parts the request names
no coordinates and no current sizes ("the middle bearing becomes a 608", "the heads of the three screws stand
1 mm proud, deepen their counterbores"). Opus answered once per condition: six pictures only, face list only,
or both. It got **24 of 24 in all three** (exact 95% interval 86 to 100 for each). With pictures only, the code
it writes measures the part. The requests were written by Claude, the same kind of model that was tested, each
with one intended reading, and most concern holes. Real requests may be vaguer and harder.

**The small model carries over only to what it was taught.** The same 50 edits, success % over 8 attempts:

| model | prompt | all 50 | 18 with only resize, move or delete a hole | other 32 |
|---|---|---|---|---|
| untrained 4B | training format | 0.2 | 0.7 | 0 |
| **SFT 16k** | training format | **19.2 [9.2, 30.8]** | **53.5 [31.2, 75.7]** | 0 |
| SFT 16k | real-part format | 1.8 [0.0, 5.2] | 4.9 [0.0, 14.6] | 0 |
| Claude Opus 5.6, one attempt | real-part format | 94.0 [86.0, 100.0] | 88.9 | 96.9 |

- Synthetic training does transfer to real geometry for familiar edits, from about 0 to about half.
- It gives nothing on fillets, chamfers and face extrusion, which it never saw, and it breaks when the prompt
  changes. The training format also rounds to 2 decimals, which costs some of the hole tasks.
- The two formats differ in more than wording: only the real one lists arcs properly and allows all of build123d.

So local edits with a clear target are close to solved for a frontier model, on real parts too. This says nothing
about vague requests, assemblies or design trade-offs. Faces thinner than the tolerance are not scored here, and the prompt gives 4 decimals.

This part cost about $3 on one RTX 4090, plus about $1 for the real parts.

```bash
python scripts/build_dataset.py --out data16k --train 16000 --eval 200
python scripts/train_sft.py --model Qwen/Qwen3.5-4B --data data16k/train.jsonl --out runs/sft16k \
  --usd-per-hour 0.89 --max-usd 2.8 --save-steps 250
python scripts/two_turns.py --model m --data data16k/eval.jsonl --out two.jsonl
python scripts/build_real.py --picks scripts/real_picks.json --out real   # needs pyarrow, fsspec, aiohttp
python scripts/build_intent.py --real real --out intent                 # needs a display, Xvfb is enough
python scripts/score_real.py --data real/real.jsonl --replies replies.jsonl --out scored.jsonl
```

## Setup

- **Data:** 3,998 training tasks. sha256 of the splits: train `ccf461bb`, eval `3976ce28`.
- **SFT:** 1 epoch, 250 steps, batch 16, lr 1e-4 cosine, LoRA r=32 on all linear layers. 35 minutes.
- **RL start:** step 40 of that same run, so taken partway through a longer cosine schedule, not a
  separate short run. Steps 20, 40 and 80 scored 28.2%, 51.2% and 60.4% on `eval`; 40 was the middle.
- **GRPO:** 200 steps, 8 tasks x 8 attempts, lr 5e-6, temperature 1.0, seeds 0 and 1. For a given seed
  only the reward changes. About 1 h 45 min per run on an A100 80 GB PCIe.
- **Versions:** Python 3.12.3, torch 2.14.0, vllm 0.35.0, trl 1.20.0, transformers 5.25.1, peft 0.22.0,
  datasets 5.2.0, build123d 0.10.0, open3d 0.20.0. Image `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`.

```bash
python scripts/build_dataset.py --out data --train 4000 --eval 200
python scripts/train_sft.py --model Qwen/Qwen3.5-4B --data data/train.jsonl --out runs/sft \
  --usd-per-hour 0.89 --max-usd 1.5 --save-steps 10
python scripts/merge_adapter.py Qwen/Qwen3.5-4B runs/sft/checkpoint-40 runs/start/merged

# for R in faces iou, for S in 0 1
python scripts/train_grpo.py --model runs/start/merged --data data/train.jsonl --reward $R \
  --out runs/r2-$R-s$S --steps 200 --seed $S --lr 5e-6 --save-steps 50 --usd-per-hour 2.09 --max-usd 4.2

# for each model, for SPLIT in eval transfer; add --n 1 for greedy
vllm serve <model> --served-model-name m --max-model-len 8192 --gpu-memory-utilization 0.9
python scripts/rollout.py --model m --data data/$SPLIT.jsonl --out <name>-$SPLIT.jsonl

python scripts/compare.py iou=iou-eval.jsonl faces=faces-eval.jsonl --pairs iou:faces
```

To pool two seeds, concatenate their rollout files before `compare.py`.

## Cost

About **$26** on Runpod, disks included: $1.40 for the base measurement, SFT and tests on an RTX 4090,
and about $24.60 for GRPO and the final measurements on two A100s. Of this, $22.66 was already on the
bill when this was written; the last hour of the A100s is computed from their rate.

## What changed along the way

- **Prompt.** With the original prompt the base model scored 0.2% on 526 attempts, mostly by guessing
  the API. The prompt now names the allowed calls and shows one example. It was tuned on training tasks only.
- **Sandbox.** The memory limit made every reply fail on machines with many cores. Fixed, along with the
  worker count and the number of geometry threads.
- **Tasks.** Double edits that cancel out are dropped. One `transfer` task was lost on the first pod,
  so all `transfer` comparisons use the 199 in common.
- **Base on `eval`** was scored again with the fixed code: 34 false timeouts and crashes went away, success
  did not change.

## Limits

- Parts are synthetic and simple, and the benchmark is our own. Nothing here speaks for industrial parts.
- Two seeds, one model, one starting point, 200 steps. A longer run could separate the rewards or not.
- The learning rate was not tuned per reward. The first round shows that it can reverse the order.
- The reward only sees geometry, so `faces` is close to the metric `success`. That favours it by design.
- The benchmark is too easy for frontier models, and `transfer` scores are slightly low because of the
  rounded coordinates (see the follow-up).
- Replies generated during GRPO training were not saved; those from every measurement were.
