import unittest

from bacamudah.agent import run_agent
from bacamudah.lexical import simplify_lexical, structure
from bacamudah.prompts import build_messages


def count(text):
    return len(text.split()) + 2


class V3Tests(unittest.TestCase):
    def test_lexical_preserves_numbers_quotes_links_acronyms(self):
        source = 'Implementasi metode AI melakukan pengukuran 10%. "implementasi" https://contoh.id/implementasi'
        actual = simplify_lexical(source)
        self.assertEqual(actual, 'Penerapan metode AI mengukur 10%. "implementasi" https://contoh.id/implementasi')

    def test_lexical_does_not_replace_parts_of_words(self):
        self.assertEqual(simplify_lexical("pra-implementasi dan ImplementasiProyek"), "pra-implementasi dan ImplementasiProyek")

    def test_rule_only_skips_qwen(self):
        source = "Sistem melakukan pengukuran suhu."
        expected = "Sistem mengukur suhu."
        def forbidden(*args):
            self.fail("Qwen harus dilewati setelah aturan berhasil")
        result = run_agent(source, 3, {source: .85, expected: .2}.__getitem__, forbidden, count)
        self.assertEqual(result["hasil"], expected)
        self.assertEqual(result["metode"], "Aturan kosakata")
        self.assertEqual(result["putaran_qwen"], 0)
        self.assertLess(result["struktur_akhir"]["words"], result["struktur_awal"]["words"])

    def test_best_prior_not_failed_candidate(self):
        source = "Sistem mengindikasikan gangguan."
        rule = "Sistem menunjukkan gangguan."
        calls = []
        def gen(original, previous, attempt):
            calls.append(previous)
            return "Indikator masalah sistem berpotensi mengalami komplikasi." if attempt == 1 else "Sistem menunjukkan ada masalah."
        scores = {source: .9, rule: .7, "Indikator masalah sistem berpotensi mengalami komplikasi.": .95, "Sistem menunjukkan ada masalah.": .25}
        result = run_agent(source, 3, scores.__getitem__, gen, count)
        self.assertEqual(calls, [rule, rule])
        self.assertEqual(result["akhir"], .25)
        self.assertEqual(result["putaran_qwen"], 2)

    def test_duplicate_skips_rescoring(self):
        calls = []
        def score(text):
            calls.append(text)
            return .9 if text == "Teks asli." else .7
        r = run_agent("Teks asli.", 3, score, lambda *args: "Teks baru.", count)
        self.assertEqual(calls, ["Teks asli.", "Teks baru."])
        self.assertEqual(r["akhir"], .7)
        self.assertIn("duplikat", r["trace"][-1]["status"])
        self.assertIn("sulit", r["status"])

    def test_safety_guards(self):
        source = "Sistem AI tidak akan mengubah nilai 20 persen pada data."
        for candidate in ["Sistem AI akan mengubah nilai 20 persen pada data.",
                          "Sistem tidak akan mengubah nilai 20 persen pada data.",
                          "AI tidak 20.",
                          "Sistem AI tidak akan mengubah nilai 30 persen pada data."]:
            with self.subTest(candidate=candidate):
                seen = []
                def score(text):
                    seen.append(text)
                    return .9
                r = run_agent(source, 1, score, lambda *args: candidate, count)
                self.assertEqual(seen, [source])
                self.assertEqual(r["hasil"], source)
                self.assertIsNone(r["trace"][-1]["skor_sulit"])

    def test_no_label_threshold_manipulation(self):
        r = run_agent("Teks awal.", 1, lambda _: .51, lambda *args: "Teks baru.", count)
        self.assertEqual(r["akhir"], .51)
        self.assertIn("sulit", r["trace"][0]["label"].lower())

    def test_strategies_differ_keep_original(self):
        prompts = [build_messages("ABC tidak berubah 12 kali.", "Versi awal", i)[1]["content"] for i in range(1,4)]
        self.assertEqual(len(set(prompts)), 3)
        self.assertTrue(all("ABC tidak berubah 12 kali." in p and "Versi awal" in p for p in prompts))

    def test_structure(self):
        self.assertEqual(structure("Satu dua. Tiga empat lima.")["words_per_sentence"], 2.5)


if __name__ == "__main__":
    unittest.main()
