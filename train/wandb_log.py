"""Optional Weights & Biases logging for every training run (teacher's request, task 2.26).

Off by default. It turns on when the environment has WANDB_MODE=online or WANDB_MODE=offline
(online needs WANDB_API_KEY in .env; never put the key in a file or a log). What is sent:
  - per training step: gradient L2 norm of each top-level module and the total norm (after AMP
    unscaling), the batch loss, and the learning rate;
  - every `hist_every` steps: histograms of weights and gradients (wandb.watch);
  - per epoch: train loss, validation loss, validation Macro-F1, seconds;
  - at the end: best epoch, validation Macro-F1 and the run provenance (commit, dirty flag, split
    SHA-256, seed, library versions, leak summary).
Only numbers, IDs and config values are sent: no tweet or headline text, nothing from test.
"""
import math
import os

PROJECT = "financial-sentiment-dl"
ACTIVE_MODES = ("online", "offline")


def wandb_enabled(env=None):
    """Return True when WANDB_MODE asks for online or offline logging."""
    return (env if env is not None else os.environ).get("WANDB_MODE", "").lower() in ACTIVE_MODES


def grad_norms(model):
    """Return {'grad_norm/<module>': L2 norm, ..., 'grad_norm/total': L2 norm} over parameters with gradients.

    Modules are the model's top-level children (e.g. embedding, lstm, attn, out). Parameters without
    a gradient (frozen or unused) are skipped.
    """
    sums, total = {}, 0.0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        sq = float(param.grad.detach().float().pow(2).sum())
        module = name.split(".", 1)[0]
        sums[module] = sums.get(module, 0.0) + sq
        total += sq
    out = {f"grad_norm/{m}": math.sqrt(s) for m, s in sums.items()}
    out["grad_norm/total"] = math.sqrt(total)
    return out


class NullLogger:
    """Does nothing; used when W&B is off so the training loop needs no branches."""

    def step(self, model, loss, lr):
        pass

    def epoch(self, row):
        pass

    def finish(self, summary):
        pass


class WandbLogger:
    """Thin wrapper around one wandb run. `wandb_module` can be a fake in tests."""

    def __init__(self, cfg, seed, model, wandb_module=None, hist_every=50, project=PROJECT):
        if wandb_module is None:
            try:                                  # Python 3.12+ has no distutils; wandb's docker-pycreds
                import setuptools  # noqa: F401  # still imports it, and setuptools provides a copy
            except ImportError:
                pass
            import wandb as wandb_module          # imported only when logging is on
        self.wandb = wandb_module
        self.step_no = 0
        self.run = wandb_module.init(
            project=cfg.get("logging", {}).get("wandb_project", project),
            name=f"{cfg['experiment']}-seed{seed}", group=cfg["experiment"],
            tags=[cfg["experiment"], cfg.get("rq", "")], config={**cfg, "seed": seed}, reinit=True)
        wandb_module.watch(model, log="all", log_freq=hist_every)

    def step(self, model, loss, lr):
        """Log gradient norms, loss and learning rate for one optimizer step (call before optimizer.step)."""
        self.step_no += 1
        self.wandb.log({"train/batch_loss": float(loss), "train/lr": float(lr), **grad_norms(model)},
                       step=self.step_no)

    def epoch(self, row):
        """Log one epoch row from the training history (epoch, train_loss, val_loss, val_macro_f1, seconds)."""
        self.wandb.log({f"epoch/{k}": v for k, v in row.items()}, step=self.step_no)

    def finish(self, summary):
        """Write the final summary (best epoch, Macro-F1, provenance) and close the run."""
        for key, value in summary.items():
            self.run.summary[key] = value
        self.run.finish()


def make_logger(cfg, seed, model, env=None, wandb_module=None):
    """Return a WandbLogger when WANDB_MODE is online/offline, otherwise a NullLogger."""
    if not wandb_enabled(env):
        return NullLogger()
    return WandbLogger(cfg, seed, model, wandb_module=wandb_module)
