import tempfile
from pathlib import Path
import unittest

import numpy as np

from broad_metrics import evaluate, paired_interval, summarize
from broad_transforms import RetrievalTransform
from broad_encoders import input_views
from collect_audit_cohort import artist_components


class BroadBenchmarkTests(unittest.TestCase):
    def test_transforms_fit_only_training_and_roundtrip(self):
        rng = np.random.default_rng(42)
        train, query = rng.normal(size=(50, 12)), rng.normal(size=(5, 12)) + 100
        for kind in ('raw', 'centered', 'white64', 'lda', 'nca'):
            model = RetrievalTransform(kind, True).fit(train, np.repeat(['a', 'b'], 25))
            before = model.offset.copy()
            result = model.transform(query)
            self.assertTrue(np.array_equal(before, model.offset))
            self.assertTrue(np.allclose(model.offset, train.mean(axis=0)))
            self.assertTrue(np.allclose(np.linalg.norm(result, axis=1), 1))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'model.npz'
                model.save(path)
                self.assertTrue(np.allclose(result, RetrievalTransform.load(path).transform(query)))

    def test_macro_average_does_not_overweight_larger_genre(self):
        rows = [{'id': str(i), 'artist_group': str(i), 'genre': 'pop', 'ap_at_10': 1.,
                 'precision_at_10': 1., 'family_overlap_at_10': 1.} for i in range(9)]
        rows.append({'id': '9', 'artist_group': '9', 'genre': 'country', 'ap_at_10': 0.,
                     'precision_at_10': 0., 'family_overlap_at_10': 0.})
        self.assertAlmostEqual(summarize(rows)['map_at_10'], .9)
        self.assertAlmostEqual(summarize(rows)['macro_map_at_10'], .5)
        interval = paired_interval(rows, rows, 20)
        self.assertEqual(interval['macro_map_at_10']['ci95'], [0., 0.])

    def test_relevance_and_overlap_are_separate(self):
        gallery = [{'id': str(i), 'sampling_genre': 'rock', 'genre_families': ['rock', 'pop'],
                    'split_group': str(i)} for i in range(10)]
        gallery.append({'id': 'x', 'sampling_genre': 'pop', 'genre_families': ['pop'], 'split_group': 'x'})
        query = [{'id': 'query', 'sampling_genre': 'pop', 'genre_families': ['pop'], 'split_group': 'q'}]
        g = np.vstack([np.tile([1., 0.], (10, 1)), [0., 1.]])
        score, _ = evaluate(g, np.array([[1., 0.]]), gallery, query)
        self.assertEqual(score['precision_at_10'], 0.)
        self.assertEqual(score['family_overlap_at_10'], 1.)
        with self.assertRaises(ValueError): evaluate(g, g[:1], gallery, gallery[:1])

    def test_collaborator_exclusion(self):
        self.assertIn('artist b', artist_components('Artist A feat. Artist B'))
        self.assertTrue(artist_components('Artist A & Artist B') & artist_components('Artist B'))
        self.assertTrue(artist_components('  ARTIST A ') & artist_components('artist a'))

    def test_model_specific_input_protocol(self):
        samples = np.random.default_rng(7).normal(3, 2, 8 * 24000).astype('float32')
        mert = input_views(samples, 24000, 'mert95')
        self.assertEqual(mert.shape, (3, 120000))
        self.assertTrue(np.allclose(mert.mean(axis=1), 0, atol=1e-5))
        self.assertTrue(np.allclose(mert.var(axis=1), 1, atol=1e-5))
        self.assertEqual(input_views(samples, 22050, 'clmr').shape, (3, 59049))
        with self.assertRaises(ValueError): input_views(samples[:100], 24000, 'mert95')


if __name__ == '__main__': unittest.main()
