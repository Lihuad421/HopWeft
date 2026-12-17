"""Fast offline checks. Run with python -m unittest -v."""

import itertools
import json
import unittest
from pathlib import Path

import numpy as np

import benchmark as bench
from hopweft import DEFAULT, FEATURES, Passage, build, example, rank, tokens


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.q, self.docs = example()

    def test_bridge_changes_answer(self):
        result = rank(self.q, self.docs)
        self.assertEqual(result["selected"], ("Lark Pier", "Mina Dove"))
        self.assertNotEqual(result["selected"], result["without_link_terms"])
        (link,) = result["witnesses"]
        self.assertEqual(link["text"], self.docs[0].sentences[link["sentence_index"]])

    def test_margin_is_fully_accounted_for(self):
        result = rank(self.q, self.docs)
        self.assertAlmostEqual(sum(result["contributions"].values()), result["margin"])
        self.assertEqual(set(result["contributions"]), set(FEATURES))

    def test_all_input_orders(self):
        answer = rank(self.q, self.docs)
        for order in itertools.permutations(self.docs):
            self.assertEqual(rank(self.q, list(order)), answer)

    def test_phrase_boundaries(self):
        docs = [Passage("York", ()), Passage("City", ("A short guide to Yorkshire.",))]
        self.assertFalse(build("Where is York?", docs).links)

    def test_disambiguator_and_best_witness(self):
        docs = [Passage("Arc (film)", ()), Passage("Team", ("Arc.", "Mira composed Arc."))]
        self.assertEqual(build("What did Mira compose?", docs).links, {(1, 0): 1})

    def test_two_docs_no_hallucinated_alternative(self):
        result = rank("the?", [Passage("Unit A", ()), Passage("Unit B", ())])
        self.assertIsNone(result["runner_up"])
        self.assertIsNone(result["margin"])

    def test_reject_invalid_inputs(self):
        for docs in ([self.docs[0]], self.docs * 2, [Passage(str(i), ()) for i in range(65)]):
            with self.assertRaises(ValueError):
                build(self.q, docs)
        with self.assertRaises(ValueError):
            Passage("Title", "split me first")
        with self.assertRaises(ValueError):
            rank(self.q, self.docs, [np.nan] * len(FEATURES))
        with self.assertRaises(ValueError):
            build(" ", self.docs)

    def test_unknown_words(self):
        d = build("xyz123", self.docs)
        self.assertTrue(np.isfinite(d.rows).all())
        self.assertEqual(d.rows.shape, (6, len(FEATURES)))

    def test_mixed_script(self):
        self.assertEqual(tokens("北岸 Café-7"), ("北", "岸", "café", "7"))
        grid = build("谁住在北岸", [Passage("北岸", ("林舟住在这里。",)), Passage("林舟", ())])
        self.assertEqual(len(grid.links), 1)

    def test_duplicate_mentions_have_lower_specificity(self):
        source = Passage("Alpha", ("Meet Mira Lane.",))
        other = Passage("Other", ("Meet Mira Lane.",))
        target = Passage("Mira Lane", ())
        narrow = build("Who is Alpha?", [source, target])
        wide = build("Who is Alpha?", [source, target, other])
        index = FEATURES.index("thin_link")
        self.assertGreater(narrow.rows[0, index], wide.rows[0, index])


class FittingTests(unittest.TestCase):
    def test_grouped_loss_finite_difference(self):
        rng = np.random.default_rng(77)
        x = rng.normal(size=(9, 4))
        starts, labels = np.array([0, 3, 4]), np.array([1, 3, 8])
        w = np.array([0.1, 0, 0.8, -1.3])
        loss, grad = bench.objective(w, x, starts, labels)
        self.assertGreater(loss, 0)
        for i, delta in enumerate(np.eye(4) * 1e-5):
            plus, minus = (bench.objective(w + z, x, starts, labels)[0] for z in (delta, -delta))
            self.assertAlmostEqual((plus - minus) / 2e-5, grad[i], places=7)

    def test_labels_cannot_change_features(self):
        q, docs = example()
        row = {
            "question": q,
            "id": "case",
            "type": "bridge",
            "context": {"title": [p.title for p in docs], "sentences": [p.sentences for p in docs]},
            "supporting_facts": {"title": [docs[0].title, docs[1].title]},
        }
        first = bench.featurize(row)
        row.update(
            type="comparison",
            answer="fake",
            supporting_facts={"title": [p.title for p in docs[2:]]},
        )
        second = bench.featurize(row)
        self.assertNotEqual(first[1], second[1])
        np.testing.assert_array_equal(first[0], second[0])

    def test_large_logits_and_uneven_groups(self):
        x = np.array([[9000.0], [8999.0], [-9001.0]])
        loss, grad = bench.objective(np.ones(1), x, np.array([0, 2]), np.array([0, 2]))
        self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())
        np.testing.assert_array_equal(bench.choices(x[:, 0], np.array([0, 2])), [0, 2])

    def test_published_model_and_counts(self):
        report = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
        self.assertEqual(list(FEATURES), report["features"])
        np.testing.assert_allclose(DEFAULT, report["weights"], atol=1e-6)
        m = report["metrics"]
        delta = m["HopWeft"]["both_found"] - m["simple_mention_refit"]["both_found"]
        pair = m["paired_vs_simple_mention"]
        self.assertEqual(delta, pair["improved"] - pair["regressed"])


if __name__ == "__main__":
    unittest.main()
