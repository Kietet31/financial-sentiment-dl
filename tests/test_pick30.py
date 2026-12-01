import unittest
from scripts.pick30 import select_candidates


class TrialSampleTests(unittest.TestCase):
    def test_reproducible_and_candidates_only(self):
        rows = [{'id': str(i), 'url': f'https://example.com/{i}', 'pool': 'test_candidate', 'text': 'private'} for i in range(40)]
        rows.append({'id': 'other', 'url': 'https://example.com/other', 'pool': 'other'})
        sample = select_candidates(rows)
        self.assertEqual(sample, select_candidates(reversed(rows)))
        self.assertEqual(len(set(i for i, _ in sample)), 30)
        self.assertNotIn('other', {i for i, _ in sample})
        with self.assertRaises(ValueError):
            select_candidates(rows + [rows[0]])

    def test_written_files_hold_ids_only(self):
        # URL slugs repeat 2026 headline text, so neither script may write a url column.
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        from scripts import pick30, pick300
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pool = root / 'pool.jsonl'
            pool.write_text(''.join(json.dumps({'id': f'id{i:04}', 'url': f'https://example.com/slug-{i}',
                                                'pool': 'test_candidate'}) + '\n' for i in range(400)),
                            encoding='utf-8')
            trial = root / 'trial.csv'
            with mock.patch.object(sys, 'argv', ['pick30', '--input', str(pool), '--output', str(trial)]):
                pick30.main()
            selection, assignment = root / 'test300.csv', root / 'assignment.csv'
            with mock.patch.object(sys, 'argv', ['pick300', '--input', str(pool), '--exclude', str(trial),
                                                 '--selection', str(selection), '--assignment', str(assignment)]):
                pick300.main()
            for path, count in ((trial, 30), (selection, 300)):
                lines = path.read_text(encoding='utf-8').splitlines()
                self.assertEqual(lines[0], 'id')
                self.assertEqual(len(lines), count + 1)
                self.assertFalse(any('http' in line or ',' in line for line in lines))


if __name__ == '__main__':
    unittest.main()
