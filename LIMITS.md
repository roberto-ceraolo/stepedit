# Looking for tasks a frontier model gets wrong

Claude Opus 5.6, default effort, December 2026. The tasks were written by a Claude model too. A failure counts
as a limit only if the task has a verified solution, it repeats in at least 4 of 5 attempts, it survives
tools (run code, see the result, never told if it is right), and reading it shows no fault in the task.

## Result: one confirmed failure in 84 usable tasks

| tasks, one attempt, no tools | solved |
|---|---|
| A. rebuild a real part from a dimensioned drawing, 36 to 56 faces | 9 of 10 |
| B. a change that must propagate, on STEP with no history (gear teeth, bend angle, sheet thickness...) | 10 of 10 |
| C. fit between given parts: route a tube past 13 obstacles; bracket to a tilted face | 9 of 10 |
| D. 15 edits in a row, each relative to earlier ones | 10 of 10 |
| C, harder: three tubes at once, 16 obstacles | 5 of 5 |
| D, harder: 60 edits in a row | 5 of 5 |
| A, harder: 70 to 143 faces | 6 of 7, one more task void |
| E. fill the 3 holes ringed in red on a screenshot, among 10 to 125 holes | 27 of 27, four more tasks void |

- The two failures in the first four rows were slips: repeated five times each, 9 of 10 attempts passed.
- Passing answers of A, B and D (first level) were compared with the target again by volume, or volume and area;
  they match (largest gap: 0.3% of area, on the gear).
- Scale alone did not help. When everything is written down and the problem can be programmed, the model writes the
  program: a state tracker for 60 edits, a path search for the tubes.

## The confirmed failure

`drawing80-00824245`, a 5 m machine frame with 102 faces: 0 of 5 without tools, 0 of 3 with tools. One answer did not
give a single solid; the ones compared in detail share one error. Two slanted shapes overlap in the front view. One
ends 50 mm before the other in depth, which a line that stops 13 pixels early in the top view shows. The model extends
both to the same depth. With tools it ran its code once or twice, compared "by eye", and reported the part as rebuilt.

One part is a lead, not a measured weakness. The guess to test: overlapping shapes whose depth must be read from another view.

## Faults of the tests, not of the model

- `drawing80-00868681` failed 4 of 5, but the radius of some rounds was not on the drawing. Void. With tools it passed 3 of 3.
- Four screenshot tasks ringed a counterbored hole while the target filled only part of it. The model filled all of it. Void.
- Three answers failed because the sandbox lacked `hasattr` and `callable`. Fixed, and the same answers then passed.

The generators now refuse the first two kinds. The counts above come from the tasks as they were before that fix.

## Reproduce

    python scripts/build_limits.py --real <folder of real-*/input.step> --out out      # needs a display, Xvfb is enough
    STEPEDIT_CPU_SECONDS=60 python scripts/score_limits.py --tasks out/tasks-....jsonl --replies replies.jsonl --out scored.jsonl
