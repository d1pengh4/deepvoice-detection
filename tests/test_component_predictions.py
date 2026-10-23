import unittest
from scripts.score_component_predictions import score_rows
from src.data.mix import COMPOSITION_CASES, label_row


class ScoreTests(unittest.TestCase):
    def rows(self):
        rows = []
        for i, (v, m) in enumerate(COMPOSITION_CASES):
            r = dict(id=str(i), **label_row(v, m))
            for axis, key in [('FILE', 'label'), ('VOICE', 'voice_fake'), ('MUSIC', 'music_fake')]:
                r[axis + '_FAKE_PROB'] = float(r[key] or 0)
            for axis in ('VOICE', 'MUSIC'):
                r[axis + '_PRESENT_PROB'] = float(r['has_' + axis.lower()])
            rows.append(r)
        return rows

    def test_perfect_and_absent_masking(self):
        rows = self.rows()
        for r in rows:
            if not r['has_voice']:
                r['VOICE_FAKE_PROB'] = .87
            if not r['has_music']:
                r['MUSIC_FAKE_PROB'] = .93
        self.assertAlmostEqual(score_rows(rows)['score'], 1.)

    def test_constant_predictions(self):
        rows = self.rows()
        for r in rows:
            for key in list(r):
                if key.endswith('_PROB'):
                    r[key] = .5
        self.assertAlmostEqual(score_rows(rows)['score'], .5)

    def test_duplicate_rejected(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            score_rows(rows + rows[:1])
