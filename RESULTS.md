# Results: does a better geometric reward train a better editor?

Run on 25-26 December 2026. Model: Qwen3.5-4B with a LoRA adapter.

**Short answer.** Slightly, and not proven. From the same start, GRPO with the face-level reward
(`faces`) ended 1.2 points above GRPO with volume IoU on `eval` and 1.7 on `transfer`. The sign is the
same for both seeds, but two seeds are an indication, not proof. Both rewards improved the model by
10 to 13 points, and neither reached plain SFT on all the data, which is the best model here.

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
- No frontier model was measured on these tasks, so there is no claim about how this model compares.
- Replies generated during GRPO training were not saved; those from every measurement were.
