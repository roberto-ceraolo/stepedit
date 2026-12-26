# stepedit

Editing STEP parts as a verifiable RL environment. A model gets the faces of a part
as text and an instruction ("Move the 9 mm hole by 12 mm in the -Y direction"), and
writes build123d code. The result is checked face by face against the exact target.

The part has no feature history: the model edits the solid, as it would have to with
a STEP file from a supplier.

## Reward

`0.4 * soft + 0.6 * strict`, exactly 1 only for an exact edit.

- **strict**: share of faces changed correctly, times the share of other faces intact.
- **soft**: share of the initial surface error removed, so partial progress counts.

Returning the input unchanged earns 0. Invalid code, several solids or a timeout earn 0.

## Tasks

12 kinds of edit (holes, patterns, counterbores, bosses, pockets, base length) in three levels:

1. one edit, target given by position
2. rotated part, target named by its size when that is unambiguous
3. two edits in a row

Splits: `train`, `eval` (same families, new seeds), `transfer` (flanges, never trained on).
Every task has a reference solution that was executed and earned 1.

## Run it

```bash
pip install -e ".[train,dev]" && pytest
python scripts/build_dataset.py --train 4000 --eval 200
scripts/preflight.sh Qwen/Qwen3.5-4B 0.89

# 1. Is there a signal? Prints GO, NO SIGNAL or TOO EASY.
vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 &
python scripts/rollout.py --model Qwen/Qwen3.5-4B --data data/eval.jsonl --out base.jsonl

# 2. Supervised, then RL. Both stop and save when the money is spent.
python scripts/train_sft.py  --model Qwen/Qwen3.5-4B  --usd-per-hour 0.89 --max-usd 5
python scripts/train_grpo.py --model runs/sft/merged  --usd-per-hour 2.09 --max-usd 25

# 3. Serve each checkpoint and repeat step 1 on eval.jsonl and transfer.jsonl (--n 1 is greedy).
```

`scripts/pod_gonogo.sh` runs the base measurement and a trainer smoke test unattended on a
rented pod, prints the results to the log and deletes the pod when done.

`--max-usd` stops the training, not the machine. Shut the pod down yourself.

## Does the reward matter?

Same start, same money, only the reward differs. Compare exact edits (`success`) and
intact faces (`preserved`) on `eval` and `transfer`, never the training reward itself.

```bash
python scripts/train_grpo.py --model runs/sft/merged --reward faces --out runs/faces --usd-per-hour 2.09 --max-usd 12
python scripts/train_grpo.py --model runs/sft/merged --reward iou   --out runs/iou   --usd-per-hour 2.09 --max-usd 12
```

IoU is what most CAD papers reward. On these tasks the unchanged input already scores
high on it, so it says little about whether the edit was made.

**Measured:** `faces` ended 1 to 2 points above `iou` on two seeds, an indication and not proof.
SFT alone took Qwen3.5-4B from 3% to 78% exact edits with 4k tasks and to 94% with 16k.
Claude Opus 5.6 solves nearly all of these tasks without training: the benchmark is easy. Numbers and limits in [RESULTS.md](RESULTS.md).

## Limits

- Parts are synthetic and simple: planes and cylinders, 3 to 9 features. Good scores here
  do not imply good scores on industrial parts. Check CADGenBench editing and neuralCAD-Edit.
- Exact means within 0.1% of the part diagonal, about 0.2 mm on these parts.
- The sandbox stops a model from reading the answer. It is not a security boundary:
  train in a disposable container.

`stepedit/faces.py` was first written as a patch for CADGenBench (Apache-2.0).
