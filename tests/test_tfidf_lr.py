import json
import tempfile
import unittest
from pathlib import Path

from evaluate.metrics import read_preds
from models.tfidf_lr import predict_test, run
from train.data import DEFAULT_RAW, LABELS, sha256_file, write_split


class BaselineTests(unittest.TestCase):
    def test_frozen_e0_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"id": label, "text": f"{label} market {label}", "label": label} for label in LABELS]
            first, second = [root / p for p in DEFAULT_RAW]
            first.parent.mkdir(parents=True)
            first.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            second.touch()
            digest = write_split(root / "split.jsonl", [(row["id"], "train") for row in rows])
            hashes = {"split.jsonl": digest, **{p: sha256_file(root / p) for p in DEFAULT_RAW}}
            config = {"experiment": "E0", "data": {"split_file": "split.jsonl", "split_sha256": digest},
                      "model": {"ngram_range": [1, 2], "min_df": 1, "C": 1.0}, "seeds": [1]}
            (root / "configs").mkdir()
            (root / "configs/E0.yaml").write_text(json.dumps(config), encoding="utf-8")

            def synthetic_set(name, **_):
                return {f"{name}-{label}": (label, None) for label in LABELS}

            predict_test(root, load_set=synthetic_set, expected_hashes=hashes)
            out = root / "results/test/E0/seed1"
            for name in ("T1", "T2", "T3"):
                preds = read_preds(out / f"preds_{name}.jsonl")
                self.assertEqual(set(preds), set(synthetic_set(name)))
                for index, label in enumerate(LABELS):
                    self.assertEqual(max(range(3), key=preds[f"{name}-{label}"].__getitem__), index)
            self.assertTrue((out / "provenance.json").is_file())
            with self.assertRaises(FileExistsError):
                predict_test(root, load_set=synthetic_set, expected_hashes=hashes)

    def test_validation_only_and_hash_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows, assignments = [], []
            for index, label in enumerate(('bearish', 'neutral', 'bullish')):
                for n in range(4):
                    identifier = f'{index}-{n}'
                    rows.append({'id': identifier, 'text': f'{label} market {label}', 'label': label})
                    assignments.append((identifier, 'train' if n < 2 else 'validation' if n == 2 else 'test'))
            raw = root / 'raw.jsonl'
            raw.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            digest = write_split(root / 'split.jsonl', assignments)
            cfg = {'experiment': 'E0', 'data': {'split_file': 'split.jsonl', 'split_sha256': 'bad',
                   'raw_files': ['raw.jsonl']}, 'model': {'ngram_range': [1, 2], 'min_df': 1, 'C': 1.0}, 'seeds': [1]}
            with self.assertRaises(ValueError):
                run(cfg, root)
            cfg['data']['split_sha256'] = digest
            self.assertAlmostEqual(run(cfg, root), 1.0)
            out = root / 'results/E0/seed1'
            predictions = [json.loads(line) for line in (out / 'preds_validation.jsonl').read_text().splitlines()]
            self.assertEqual({p['id'] for p in predictions}, {'0-2', '1-2', '2-2'})
            for prediction in predictions:
                self.assertEqual(len(prediction['probs']), 3)
                self.assertAlmostEqual(sum(prediction['probs']), 1, places=5)
            self.assertFalse((out / 'preds_test.jsonl').exists())
            metadata = json.loads((out / 'run.json').read_text())
            self.assertEqual(metadata['seed'], 1)
            self.assertIn('commit', metadata)
            self.assertIn('elapsed_seconds', metadata)


if __name__ == '__main__':
    unittest.main()
