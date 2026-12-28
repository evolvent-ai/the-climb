"""Small, line-oriented progress callback for long L3 research runs."""

from __future__ import annotations

import json
import time

from pytorch_lightning import Callback


class EpochProgress(Callback):
    """Emit one machine-readable line per completed epoch, never per step."""

    def __init__(self) -> None:
        super().__init__()
        self._started: float | None = None

    def on_train_start(self, trainer, pl_module) -> None:
        self._started = time.monotonic()
        if trainer.is_global_zero:
            print(
                json.dumps(
                    {
                        "event": "train_start",
                        "epoch": int(trainer.current_epoch),
                        "global_step": int(trainer.global_step),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if not trainer.is_global_zero:
            return
        loss = trainer.callback_metrics.get("loss_train_epoch")
        payload = {
            "event": "epoch_end",
            "epoch": int(trainer.current_epoch) + 1,
            "global_step": int(trainer.global_step),
            "elapsed_sec": round(
                time.monotonic() - (self._started or time.monotonic()), 3
            ),
        }
        if loss is not None:
            payload["loss_train_epoch"] = float(loss.detach().cpu())
        print(json.dumps(payload, sort_keys=True), flush=True)

    def on_train_end(self, trainer, pl_module) -> None:
        if trainer.is_global_zero:
            print(
                json.dumps(
                    {
                        "event": "train_end",
                        "epoch": int(trainer.current_epoch),
                        "global_step": int(trainer.global_step),
                        "elapsed_sec": round(
                            time.monotonic()
                            - (self._started or time.monotonic()),
                            3,
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
