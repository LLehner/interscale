import time

import matplotlib.pyplot as plt
import pandas as pd
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from interscale.tl.masking import block_masking_on

#: wandb section of the efficiency scalars (it splits panels on the text before the first "/").
EFFICIENCY_PREFIX = "efficiency"


def redraws_masks(cfg) -> bool:
    """Whether the training masks are redrawn every epoch: any Bernoulli rate or spatial blocks.

    Blocks with a rate of 0 used to fall through (the check read the rate alone), leaving one fixed
    set of discs for the whole run.
    """
    return cfg.dataset.mask_percentage > 0 or block_masking_on(cfg)


def last_checkpoint_path(save: str, run_name: str) -> str:
    """``<save>/<run_name>last.ckpt``: the whole training state of a chained run (:class:`LastCheckpoint`)."""
    import os

    return os.path.join(save, f"{run_name}last.ckpt")


def unfinished_marker_path(save: str, run_name: str) -> str:
    """``<save>/<run_name>unfinished.json``: written when a chained run stops on its time budget, removed when it ends."""
    import os

    return os.path.join(save, f"{run_name}unfinished.json")


class LastCheckpoint(Callback):
    """Writes the whole training state (weights, optimiser, LR scheduler, loop counters, every callback's state) to ``path``
    at the end of every training epoch, after its validation, replacing the previous one through a temporary file.

    Lightning's own ``save_last`` writes only when a top-k checkpoint was written in the same step, so with the
    best-epoch checkpoint (``PostWarmupModelCheckpoint``, which skips the warm-up and keeps one file) it would not keep
    the latest epoch. Resuming from this file is ``trainer.fit(..., ckpt_path=path)``.
    """

    def __init__(self, path: str):
        super().__init__()
        self.path = str(path)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        import os

        if trainer.sanity_checking:
            return
        tmp = f"{self.path}.tmp"
        trainer.save_checkpoint(tmp)
        os.replace(tmp, self.path)


class TimeBudget(Callback):
    """Stops the training at the end of the first epoch that ends past ``hours`` of training (in this process).

    Unlike Lightning's ``Timer`` it keeps no state in the checkpoint (a resumed run gets a new budget), it stops only at an
    epoch's end (where :class:`LastCheckpoint` writes), and it overrides ``min_epochs``, which would otherwise keep a run
    going past the budget until the job is killed. ``fired`` tells whether it stopped the run.
    """

    def __init__(self, hours: float):
        super().__init__()
        if float(hours) <= 0:
            raise ValueError(f"the time budget must be positive, got {hours} h.")
        self.seconds = float(hours) * 3600.0
        self.start: float | None = None
        self.fired = False

    def on_train_start(self, trainer, pl_module) -> None:
        self.start = time.monotonic()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self.start is None or time.monotonic() - self.start < self.seconds:
            return
        self.fired = True
        trainer.should_stop = True
        trainer.fit_loop.min_epochs = None  # min_epochs would ignore should_stop until it is met


class PostWarmupModelCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` that ignores every epoch before ``start_epoch``.

    With ``CosineWarmupScheduler`` the LR ramps linearly over the first ``lr_warmup`` epochs, so
    a checkpoint from inside the ramp is a near-initialisation model. On small, noisy validation
    sets such an epoch can still hit the best monitored score by chance -- in chen22 sweep
    qbmsh55r 77 of 90 runs had their best val_f1_macro during warm-up, the top one at epoch 0 --
    and train() then restores it and reports it as the run's result.

    Parameters
    ----------
    start_epoch
        First (0-indexed) epoch that may be saved. Epochs before it are never candidates.
    **kwargs
        Passed to :class:`~lightning.pytorch.callbacks.ModelCheckpoint`.
    """

    def __init__(self, start_epoch: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.start_epoch = int(start_epoch)

    # Private Lightning hook (2.x); tests/test_warmup_selection.py fails if it disappears.
    def _should_skip_saving_checkpoint(self, trainer) -> bool:
        return trainer.current_epoch < self.start_epoch or super()._should_skip_saving_checkpoint(trainer)


class PostWarmupEarlyStopping(EarlyStopping):
    """``EarlyStopping`` that neither tracks a best score nor counts patience before ``start_epoch``.

    Must be used together with :class:`PostWarmupModelCheckpoint`. If only the checkpoint ignored
    warm-up, a warm-up peak would still set EarlyStopping's best score: patience would run out
    ``patience`` epochs after that peak, possibly before any post-warm-up epoch beat it.

    Parameters
    ----------
    start_epoch
        First (0-indexed) epoch whose monitored value is considered.
    **kwargs
        Passed to :class:`~lightning.pytorch.callbacks.EarlyStopping`.
    """

    def __init__(self, start_epoch: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.start_epoch = int(start_epoch)

    # Private Lightning hook (2.x); tests/test_warmup_selection.py fails if it disappears.
    def _should_skip_check(self, trainer) -> bool:
        return trainer.current_epoch < self.start_epoch or super()._should_skip_check(trainer)


class NodeMaskResampleCallback(Callback):
    """Redraws the training node mask at the start of every epoch.

    Without this, `GraphAnnDataModule` only ever samples one fixed set of masked nodes for the
    whole training run (see `GraphAnnDataModule.resample_train_mask`), so nodes outside that
    initial sample never receive direct supervision. Validation/test masks are left untouched so
    monitored metrics (e.g. `val_loss`) stay comparable across epochs.
    """

    def on_train_epoch_start(self, trainer, pl_module):
        trainer.datamodule.resample_train_mask()


class EfficiencyMonitor(Callback):
    """What a training epoch costs: throughput and peak GPU memory, for comparing attention backends.

    Logged at the end of every training epoch, under ``efficiency/``:

    - ``train_steps_per_s`` and ``train_cells_per_s``: training steps (forward, backward, optimizer
      step) and graph nodes per second of step time. Data loading between steps is left out, so
      these measure the model.
    - ``train_epoch_s``: from the epoch's start to its last training step, data loading included and
      validation (and the probes it runs) left out.
    - ``peak_gpu_mem_gib``: the most memory allocated on the module's GPU during the epoch's training
      steps. Read at the end of each step: Lightning runs validation -- and the probes with it --
      before the epoch-end hook, so a peak read there would be theirs. Absent on CPU.

    Every boundary synchronises the GPU, so a step's queued work is counted in that step; the price
    is that the CPU no longer runs ahead between steps. Built only when ``optim.log_efficiency`` is
    set (:func:`build_efficiency_monitor`).
    """

    def __init__(self, clock=time.perf_counter):
        super().__init__()
        self._clock = clock
        self._epoch_start = self._step_start = self._last_step_end = None
        self._step_seconds, self._steps, self._cells = 0.0, 0, 0
        self._peak_bytes = 0

    @staticmethod
    def _cuda(pl_module):
        device = pl_module.device
        return device if device.type == "cuda" else None

    def _now(self, pl_module) -> float:
        device = self._cuda(pl_module)
        if device is not None:
            torch.cuda.synchronize(device)
        return self._clock()

    def on_train_epoch_start(self, trainer, pl_module):
        self._step_start = self._last_step_end = None
        self._step_seconds, self._steps, self._cells = 0.0, 0, 0
        self._peak_bytes = 0
        device = self._cuda(pl_module)
        if device is not None:
            torch.cuda.reset_peak_memory_stats(device)
        self._epoch_start = self._now(pl_module)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._step_start = self._now(pl_module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._step_start is None:
            return
        self._last_step_end = self._now(pl_module)
        self._step_seconds += self._last_step_end - self._step_start
        self._steps += 1
        self._cells += int(getattr(batch, "num_nodes", 0) or 0)
        self._step_start = None
        device = self._cuda(pl_module)
        if device is not None:
            self._peak_bytes = max(self._peak_bytes, torch.cuda.max_memory_allocated(device))

    def epoch_values(self, pl_module) -> dict[str, float]:
        """This epoch's scalars, by logged name; empty before a training step has finished."""
        if self._epoch_start is None or self._last_step_end is None or self._step_seconds <= 0:
            return {}
        values = {
            f"{EFFICIENCY_PREFIX}/train_steps_per_s": self._steps / self._step_seconds,
            f"{EFFICIENCY_PREFIX}/train_cells_per_s": self._cells / self._step_seconds,
            f"{EFFICIENCY_PREFIX}/train_epoch_s": self._last_step_end - self._epoch_start,
        }
        if self._cuda(pl_module) is not None:
            values[f"{EFFICIENCY_PREFIX}/peak_gpu_mem_gib"] = self._peak_bytes / 2**30
        return values

    def on_train_epoch_end(self, trainer, pl_module):
        for name, value in self.epoch_values(pl_module).items():
            pl_module.log(name, value, on_step=False, on_epoch=True, batch_size=1)


def build_efficiency_monitor(cfg):
    """An :class:`EfficiencyMonitor`, or None unless ``optim.log_efficiency`` is set."""
    return EfficiencyMonitor() if cfg.optim.get("log_efficiency", False) else None


def train_gene_means(data_list) -> torch.Tensor:
    """``[G]``: each gene's mean over every spot of the training graphs, for ``optim.center_targets``.

    Read from ``data.x``, which the masking never touches (``apply_mask`` corrupts a clone).
    """
    return torch.cat([data.x.float() for data in data_list]).mean(0)


class StepOffsetWandbLogger(WandbLogger):
    """A ``WandbLogger`` whose ``trainer/global_step`` continues across the phases of a schedule.

    Every phase of a staged run (``train._schedule``) is its own ``Trainer``, whose global step
    starts at 0. One logger serves all phases; after each one the training driver adds that
    phase's steps to ``step_offset``, so the next phase's points come after it on the x axis
    instead of on top of it. With a single phase the offset stays 0 and nothing changes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_offset = 0

    def log_metrics(self, metrics, step: int | None = None) -> None:
        """Log ``metrics`` at ``step`` plus the steps of the phases before."""
        super().log_metrics(metrics, None if step is None else step + self.step_offset)


class MetricsHistory(Callback):
    def __init__(self):
        super().__init__()
        self.history = []

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        # Convert tensor values to float
        epoch_dict = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
        epoch_dict["epoch"] = trainer.current_epoch
        self.history.append(epoch_dict)

    def on_test_epoch_end(self, trainer, pl_module):
        print("on_test_epoch_end", trainer.current_epoch)
        metrics = trainer.callback_metrics
        # Convert tensor values to float
        epoch_dict = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
        epoch_dict["epoch"] = trainer.current_epoch

        # Record metrics every 10 epochs or at the end of training
        if trainer.current_epoch % 5 == 0 or trainer.current_epoch == trainer.max_epochs - 1:
            self.history.append(epoch_dict)

    def plot_history(self, subset_term=None):
        history = pd.DataFrame(self.history)
        if subset_term is not None:
            history = history[[c for c in history.columns if subset_term in c]]
        ax = history[[c for c in history.columns if "train" in c]].plot()
        plt.gca().set_prop_cycle(None)
        history[[c for c in history.columns if "val" in c]].plot(style="--", ax=ax)
        # plt.gca().set_prop_cycle(None)
        # history[[c for c in history.columns if 'test' in c]].plot(style=':', ax=ax)
        plt.grid(True)
        plt.xlabel("Epoch")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.show()
