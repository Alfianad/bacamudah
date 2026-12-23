import unittest
from collections import Counter
from bacamudah.agent import numbers, run_agent


def word_count(text):
    return len(text.split()) + 2


class AgentTests(unittest.TestCase):
    def test_easy_bypass(self):
        def forbidden(*args):
            self.fail("LLM dipanggil padahal input mudah")
        result = run_agent("Teks mudah.", 3, lambda _: .1, forbidden, word_count)
        self.assertEqual(result["hasil"], "Teks mudah.")
        self.assertEqual(len(result["trace"]), 1)

    def test_loop_until_easy(self):
        scores = {"Asli 10.": .9, "Versi 10.": .6, "Mudah 10.": .2}
        r = run_agent("Asli 10.", 3, scores.__getitem__,
                      lambda a, p, i: "Versi 10." if i == 1 else "Mudah 10.", word_count)
        self.assertEqual(r["hasil"], "Mudah 10.")
        self.assertEqual(len(r["trace"]), 3)

    def test_reject_changed_number(self):
        r = run_agent("Asli 10.", 2, lambda _: .9,
                      lambda *args: "Versi 11.", word_count)
        self.assertEqual(r["hasil"], "Asli 10.")
        self.assertEqual(len(r["trace"]), 3)
        self.assertTrue(all(t["skor_sulit"] is None for t in r["trace"][1:]))

    def test_best_when_round_limit_hit(self):
        scores = {"Asli": .9, "Versi": .7, "Buruk": .95}
        r = run_agent("Asli", 3, scores.__getitem__,
                      lambda a, p, i: "Versi" if i == 1 else "Buruk", word_count)
        self.assertEqual(r["hasil"], "Versi")
        self.assertEqual(len(r["trace"]), 4)

    def test_no_improvement_keeps_original(self):
        scores = {"Asli": .6, "Buruk": .95}
        r = run_agent("Asli", 1, scores.__getitem__, lambda *args: "Buruk", word_count)
        self.assertEqual(r["hasil"], "Asli")

    def test_empty_and_long_input_rejected(self):
        for text in (" ", "kata " * 520):
            with self.assertRaises(ValueError):
                run_agent(text, 3, lambda _: .1, lambda *args: "", word_count)

    def test_numbers(self):
        self.assertEqual(numbers("Naik 1,5 % dan 20."), Counter(["1,5%", "20"]))
        self.assertEqual(numbers("10 dari 10"), Counter(["10", "10"]))


if __name__ == "__main__":
    unittest.main()
