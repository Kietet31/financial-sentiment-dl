"""Tests for train/wandb_log.py with a fake wandb module (no network, no account needed)."""
import json
import math
import os
import sys
import unittest
from unittest import mock

import torch
from torch import nn

from train.wandb_log import NullLogger, WandbLogger, grad_norms, make_logger, wandb_enabled


class FakeRun:
    def __init__(self):
        self.summary, self.finished = {}, False

    def finish(self):
        self.finished = True


class FakeWandb:
    """Records every call so tests can inspect what would be sent."""

    def __init__(self):
        self.init_kwargs, self.logs, self.watched, self.run = None, [], None, FakeRun()

    def init(self, **kwargs):
        self.init_kwargs = kwargs
        return self.run

    def watch(self, model, log, log_freq):
        self.watched = (log, log_freq)

    def log(self, data, step):
        self.logs.append((step, data))


class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(2, 2, bias=False)
        self.out = nn.Linear(2, 1, bias=False)


class WandbLogTest(unittest.TestCase):
    def test_enabled_only_for_online_or_offline(self):
        self.assertFalse(wandb_enabled({}))
        self.assertFalse(wandb_enabled({"WANDB_MODE": "disabled"}))
        self.assertTrue(wandb_enabled({"WANDB_MODE": "offline"}))
        self.assertTrue(wandb_enabled({"WANDB_MODE": "ONLINE"}))
        self.assertIsInstance(make_logger({"experiment": "E"}, 1, TwoLayer(), env={}), NullLogger)

    def test_grad_norms_by_module_hand_value(self):
        model = TwoLayer()
        model.emb.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 4.0]])   # norm 5
        model.out.weight.grad = torch.tensor([[0.0, 12.0]])              # norm 12
        norms = grad_norms(model)
        self.assertAlmostEqual(norms["grad_norm/emb"], 5.0)
        self.assertAlmostEqual(norms["grad_norm/out"], 12.0)
        self.assertAlmostEqual(norms["grad_norm/total"], 13.0)            # sqrt(25 + 144)
        model.out.weight.grad = None                                       # frozen layers are skipped
        self.assertNotIn("grad_norm/out", grad_norms(model))

    def test_logger_sends_numbers_and_summary(self):
        fake, model = FakeWandb(), TwoLayer()
        cfg = {"experiment": "E2", "rq": "RQ2", "data": {"split_sha256": "abc"}}
        logger = WandbLogger(cfg, 3, model, wandb_module=fake, hist_every=50)
        self.assertEqual(fake.init_kwargs["name"], "E2-seed3")
        self.assertEqual(fake.init_kwargs["config"]["seed"], 3)
        self.assertEqual(fake.watched, ("all", 50))
        model.emb.weight.grad = torch.ones(2, 2)
        logger.step(model, loss=0.5, lr=1e-3)
        logger.epoch({"epoch": 1, "train_loss": 0.4, "val_macro_f1": 0.7})
        logger.finish({"val_macro_f1": 0.7, "commit": "deadbeef"})
        step, data = fake.logs[0]
        self.assertEqual(step, 1)
        self.assertAlmostEqual(data["grad_norm/emb"], 2.0)
        self.assertEqual(fake.logs[1][1]["epoch/val_macro_f1"], 0.7)
        self.assertEqual(fake.run.summary["commit"], "deadbeef")
        self.assertTrue(fake.run.finished)

    def test_training_run_logs_gradients_and_no_text(self):
        # Reuse the tiny end-to-end setup; the fake module stands in for `import wandb`.
        from tests.test_train_e2e import EndToEndTest
        case = EndToEndTest("test_trains_and_writes_contract_files")
        case.setUp()
        try:
            fake = FakeWandb()
            with mock.patch.dict(os.environ, {"WANDB_MODE": "offline"}), mock.patch.dict(sys.modules, {"wandb": fake}):
                case.run_once("wb")
            steps = [d for _, d in fake.logs if "grad_norm/total" in d]
            epochs = [d for _, d in fake.logs if "epoch/val_macro_f1" in d]
            self.assertTrue(steps and all(math.isfinite(d["grad_norm/total"]) for d in steps))
            self.assertEqual(len(epochs), 2)                                   # max_epochs = 2
            self.assertIn("commit", fake.run.summary)
            self.assertTrue(fake.run.finished)
            sent = json.dumps([fake.init_kwargs["config"], [d for _, d in fake.logs]], default=str)
            self.assertNotIn("Company", sent)                                  # no tweet text is sent
        finally:
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
