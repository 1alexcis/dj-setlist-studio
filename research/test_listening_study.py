import unittest
from listening_study import score_ratings


class ListeningTests(unittest.TestCase):
    def setUp(self):
        self.study = {"study_id": "test", "tasks": [{"task_id": "Q01"}, {"task_id": "Q02"}]}
        self.key = {"Q01": {"A": "development", "B": "handcrafted", "artist_group": "a"},
                    "Q02": {"A": "handcrafted", "B": "development", "artist_group": "b"}}

    def rating(self, task="Q01", listener="person", a="4", b="2", preference="A"):
        return dict(task_id=task, listener_id=listener, a_similarity=a, b_similarity=b, preference=preference)

    def test_empty_ratings_do_not_become_results(self):
        score = score_ratings(self.study, self.key, [{"task_id": "Q01"}])
        self.assertEqual(score["rated_listener_task_pairs"], 0)
        self.assertIsNone(score["preference_counts"])
        self.assertIsNone(score["mean_rating_difference_development_minus_handcrafted"])

    def test_blind_arm_mapping_and_pair_differences(self):
        score = score_ratings(self.study, self.key, [self.rating(), self.rating("Q02", a="1", b="5", preference="B")])
        self.assertEqual(score["mean_rating_difference_development_minus_handcrafted"], 3)
        self.assertEqual(score["preference_counts"]["development"], 2)
        self.assertIsNotNone(score["rating_difference_ci95"])

    def test_bad_and_duplicate_votes_rejected(self):
        for rows in ([self.rating(), self.rating()], [self.rating(a="nan")], [self.rating(a="6")],
                     [self.rating(preference="C")], [self.rating(listener="")], [self.rating(task="unknown")]):
            with self.assertRaises(ValueError):
                score_ratings(self.study, self.key, rows)


if __name__ == "__main__":
    unittest.main()
