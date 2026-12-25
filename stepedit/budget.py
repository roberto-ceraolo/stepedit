"""Stop training before the money runs out."""
from __future__ import annotations

import time

from transformers import TrainerCallback


class BudgetStop(TrainerCallback):
    """Ends training cleanly, with a save, once ``max_usd`` of GPU time is spent.

    Counts from construction, so build it before loading the model. It stops the
    run, not the machine: shut the pod down yourself.
    """

    def __init__(self, usd_per_hour: float, max_usd: float) -> None:
        self.rate, self.limit, self.start = usd_per_hour, max_usd, time.monotonic()

    @property
    def spent(self) -> float:
        return (time.monotonic() - self.start) / 3600 * self.rate

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        if self.spent >= self.limit:
            print(f"budget reached: ${self.spent:.2f} after {state.global_step} steps", flush=True)
            control.should_training_stop = control.should_save = True
        return control
