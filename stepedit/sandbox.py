"""Run model-written CAD code against an input STEP, in a throwaway process.

The code sees ``part`` (the imported input) and must leave a solid in
``result``. Imports, dunder access and file helpers are refused, so it cannot
read the target. That stops reward hacking, not a determined attacker: run
training in a disposable container.

Importing build123d takes seconds, so children are forked from a helper that has
it loaded. The helper never touches geometry itself: OCC booleans start a thread
pool, and a fork taken after that deadlocks on its first boolean.
"""
from __future__ import annotations

import ast
import atexit
import json
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

CPU_SECONDS = int(os.environ.get("STEPEDIT_CPU_SECONDS", 10))
WALL_SECONDS = 2 * CPU_SECONDS
MEMORY_BYTES = 4 << 30  # on top of what the libraries already map
_FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "input", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "breakpoint", "help", "os", "sys", "Path", "Mesher",
})
_ALLOWED_IMPORTS = frozenset({"build123d", "math", "heapq", "itertools", "random"})
_BUILTINS = ("abs all any bool dict divmod enumerate filter float int isinstance len list map max "
             "min next pow print range reversed round set sorted str sum tuple zip "
             "Exception ValueError frozenset iter next repr slice object type KeyError TypeError IndexError "
             "hasattr callable divmod hash format complex bytes NotImplementedError ArithmeticError "
             "ZeroDivisionError StopIteration RuntimeError AssertionError __build_class__").split()


def check_code(code: str) -> str | None:
    """Reason to refuse *code*, or ``None``."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name not in _ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            bad = [] if node.module in _ALLOWED_IMPORTS and not node.level else [str(node.module)]
        elif isinstance(node, ast.Name):
            bad = [node.id] if _refused(node.id) else []
        elif isinstance(node, ast.Attribute):
            # one underscore too: the standard library keeps its own `_os` and `_sys` there
            bad = [node.attr] if _refused(node.attr) or node.attr.startswith("_") else []
        else:
            continue
        if bad:
            return f"not allowed: {bad[0]}"
    return None


def _refused(name: str) -> bool:
    return (name in _FORBIDDEN_NAMES or name.startswith("__")
            or name.startswith(("import_", "export_")))


_helper: subprocess.Popen | None = None


def run_edit(code: str, input_step: Path, out_step: Path, *, wall: float = WALL_SECONDS) -> str | None:
    """Execute *code* and write its ``result`` to *out_step*. Error text or ``None``."""
    problem = check_code(code)
    if problem:
        return problem
    global _helper
    if _helper is None or _helper.poll() is not None:
        _helper = subprocess.Popen(
            [sys.executable, "-W", "ignore", "-m", "stepedit.sandbox"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        atexit.register(_helper.kill)
    request = {"code": code, "input": str(input_step), "out": str(out_step), "wall": wall}
    _helper.stdin.write(json.dumps(request) + "\n")
    _helper.stdin.flush()
    answer = _helper.stdout.readline()
    if not answer:
        raise RuntimeError("the sandbox helper died")
    return json.loads(answer)


def _serve() -> None:
    """Helper loop: one JSON request per line in, one JSON answer per line out."""
    import build123d  # noqa: F401 - inherited by every child

    for line in sys.stdin:
        request = json.loads(line)
        error = _fork_and_wait(
            request["code"], Path(request["input"]), Path(request["out"]), request["wall"])
        print(json.dumps(error), flush=True)


def _fork_and_wait(code: str, input_step: Path, out_step: Path, wall: float) -> str | None:
    note = out_step.with_suffix(".err")
    note.unlink(missing_ok=True)
    out_step.unlink(missing_ok=True)
    pid = os.fork()
    if pid == 0:
        _child(code, input_step, out_step, note)  # never returns
    deadline = time.monotonic() + wall
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return "timeout"
        time.sleep(0.005)
    if note.exists():
        return note.read_text()
    if status != 0 or not out_step.exists():
        return "crashed or ran out of time"
    return None


def limit_occ_threads() -> None:
    """One OCC thread per process. By default it starts one per host core, 128 on some pods."""
    from OCP.OSD import OSD_ThreadPool

    OSD_ThreadPool.DefaultPool_s(1)


def _mapped_bytes() -> int:
    return int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()


def _printer(path: Path):  # type: ignore[no-untyped-def]
    log = path.open("w")

    def show(*args, sep=" ", end="\n", **_):  # type: ignore[no-untyped-def]
        if log.tell() < 20000:
            log.write(sep.join(map(str, args)) + end)
            log.flush()
    return show


def _child(code: str, input_step: Path, out_step: Path, note: Path) -> None:
    exit_code = 1
    try:
        import builtins
        import importlib
        import math

        import build123d

        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        limit_occ_threads()
        part = build123d.import_step(str(input_step))
        resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
        # Address space, not RAM: on a host with many cores the libraries alone map over 6 GB.
        limit = _mapped_bytes() + MEMORY_BYTES
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        def importer(name, *args, **kwargs):  # type: ignore[no-untyped-def]
            if name not in _ALLOWED_IMPORTS:
                raise ImportError(name)
            return build123d if name == "build123d" else importlib.import_module(name)

        scope = {k: v for k, v in vars(build123d).items() if not k.startswith("_") and not _refused(k)}
        scope["__name__"] = "edit"
        scope["__builtins__"] = {**{n: getattr(builtins, n) for n in _BUILTINS}, "__import__": importer}
        scope.update(part=part, math=math)
        if os.environ.get("STEPEDIT_PRINTS"):  # a model that iterates may read what its code prints
            scope["print"] = scope["__builtins__"]["print"] = _printer(out_step.with_suffix(".txt"))
        exec(compile(code, "<edit>", "exec"), scope)  # noqa: S102
        result = scope.get("result")
        if result is None:
            raise ValueError("no `result` was set")
        solids = result.solids()
        if len(solids) != 1:
            raise ValueError(f"`result` must be one solid, got {len(solids)}")
        if not solids[0].is_valid or solids[0].volume <= 0:
            raise ValueError("`result` is not a valid solid")
        build123d.export_step(solids[0], str(out_step))
        exit_code = 0
    except BaseException as exc:  # noqa: BLE001 - the child reports, then dies
        last = traceback.extract_tb(exc.__traceback__)
        line = next((f.lineno for f in reversed(last) if f.filename == "<edit>"), None)
        where = f" (line {line})" if line else ""
        note.write_text(f"{type(exc).__name__}: {str(exc)[:6000]}{where}")
    finally:
        os._exit(exit_code)


if __name__ == "__main__":
    _serve()
