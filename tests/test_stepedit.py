"""The environment's promises: exact edits earn 1, shortcuts earn 0, slopes slope."""
from __future__ import annotations

from dataclasses import replace

import pytest
from build123d import export_step

from stepedit.env import extract_code, score_reply, write_task
from stepedit.faces import FacedPart
from stepedit.parts import IDENTITY, Boss, Hole, PartSpec, Pocket
from stepedit.reward import EditScorer
from stepedit.sandbox import check_code, run_edit
from stepedit.tasks import EDITS, make_task, task_from_id

SPEC = PartSpec("plate", 120, 80, 12, 8, 30, (
    Hole(-40, 0, 10), Hole(0, 20, 20), Boss(40, 0, 16, 12), Pocket(0, -20, 20, 12, 5)), IDENTITY, (0, 0, 0))


def reply(code: str) -> str:
    return f"```python\n{code}\n```"


@pytest.fixture(scope="module")
def judge(tmp_path_factory):
    root = tmp_path_factory.mktemp("judge")

    def load(name: str, spec: PartSpec) -> FacedPart:
        export_step(spec.build(), str(root / f"{name}.step"))
        return FacedPart(root / f"{name}.step")

    def bore(d: float, **boss) -> PartSpec:
        hole, big, b, pocket = SPEC.features
        return replace(SPEC, features=(hole, replace(big, d=d), replace(b, **boss), pocket))

    scorer = EditScorer(load("before", SPEC), load("after", bore(28)))
    return lambda d, **boss: scorer.score(load("candidate", bore(d, **boss)))


def test_reference_solutions_earn_one_and_every_edit_kind_occurs(tmp_path) -> None:
    seen = set()
    for seed in range(60):
        task = make_task(seed, held_out=seed % 4 == 0)
        folder = str(write_task(task, tmp_path))
        assert score_reply(folder, reply(task.solution))["success"], task.instruction
        assert score_reply(folder, reply("result = part"))["total"] == 0
        seen.update(task.kinds)
    assert seen == set(EDITS)


def test_tasks_are_reproducible_and_never_empty() -> None:
    for seed in range(3000):
        task = make_task(seed)
        assert task.before != task.after
    assert task_from_id(task.task_id) == task


def test_reward_climbs_towards_the_target_and_only_the_target_succeeds(judge) -> None:
    scores = [judge(d) for d in (20, 22, 24, 26, 27, 28)]
    totals = [s.total for s in scores]
    assert totals == sorted(totals) and totals[0] == 0 and totals[-1] == 1
    assert 0.1 < totals[2] < 0.4
    assert [s.success for s in scores] == [False] * 5 + [True]


def test_wrong_direction_and_collateral_damage_cost(judge) -> None:
    assert judge(14).total == 0
    damaged = judge(28, h=20)
    assert not damaged.success and damaged.total < 0.9
    assert judge(20, h=20).total == 0


@pytest.mark.parametrize("code", [
    "import os", "from pathlib import Path", "open('x')", "part.__class__", "import_step('t.step')",
    "import build123d as b\nresult = b.import_step('t.step')", "getattr(part, 'x')", "result = (",
])
def test_code_that_could_cheat_is_refused(code) -> None:
    assert check_code(code)


@pytest.mark.parametrize("code, expected", [
    ("while True: pass", "timeout"), ("x = 1", "no `result`"), ("result = 1/0", "ZeroDivisionError"),
    ("result = part + Pos(500, 0, 0) * Box(1, 1, 1)", "one solid"), ("result = Box(1, 1, 1).faces()[0]", "one solid"),
])
def test_failures_are_reported(tmp_path, code, expected) -> None:
    folder = write_task(make_task(0), tmp_path)
    assert expected in run_edit(code, folder / "input.step", tmp_path / "out.step", wall=3)
    ok = run_edit("import math\nfrom build123d import *\nresult = part", folder / "input.step", tmp_path / "out.step")
    assert ok is None  # the helper survived


def test_code_is_taken_from_the_answer_not_the_reasoning() -> None:
    assert extract_code("<think>```python\nbad\n```</think>\n```python\ngood\n```") == "good"
    assert extract_code("no code") is None


def test_iou_barely_notices_the_edit_that_the_reward_requires(tmp_path) -> None:
    task = make_task(0)
    folder = str(write_task(task, tmp_path))
    exact = score_reply(folder, reply(task.solution), iou=True)
    untouched = score_reply(folder, reply("result = part"), iou=True)
    assert exact["iou"] == pytest.approx(1, abs=1e-6)
    assert untouched["iou"] > 0.8 and untouched["total"] == 0


def test_code_is_found_with_or_without_fences():
    from stepedit.env import extract_code

    code = "result = part\nresult -= Cylinder(1, 2)"
    assert extract_code(f"```python\n{code}\n```") == code
    assert extract_code(code) == extract_code(f"{code}\n```") == extract_code(f"```python\n{code}") == code
    assert extract_code("I would remove the hole.") is None
