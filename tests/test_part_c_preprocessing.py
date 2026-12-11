import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "part_c_text" / "gui"))

import preprocessing as pp  # noqa: E402

EGY_CFG = {
    "egy_stop": True,
    "emoji": True,
    "lex": True,
    "letters": True,
    "neg": True,
    "prefix": True,
    "stem": True,
}

MSA_CFG = {k: False for k in EGY_CFG}


class TestArabicNormalization(unittest.TestCase):
    def test_base_norm_unifies_alef_ya_and_ta_marbuta(self):
        self.assertEqual(pp.base_norm("أحمد إلى آمن"), "احمد الي امن")
        self.assertEqual(pp.base_norm("سلمى جميلة"), "سلمي جميله")

    def test_char_norm_respects_letters_flag(self):
        self.assertEqual(pp.char_norm("ثعلب ذكي ظريف ڤيديو", letters=False), "ثعلب ذكي ظريف ڤيديو")
        self.assertEqual(pp.char_norm("ثعلب ذكي ظريف ڤيديو", letters=True), "تعلب دكي ضريف فيديو")

    def test_keep_words_are_never_removed_as_stopwords(self):
        stop = pp.make_stop(EGY_CFG)
        for token in pp.KEEP:
            self.assertNotIn(pp.char_norm(token, True), stop)
        self.assertIn("ده", stop)
        self.assertIn("كده", stop)

    def test_msa_stop_excludes_egyptian_only_stopwords(self):
        stop = pp.make_stop(MSA_CFG)
        self.assertIn("في", stop)
        self.assertNotIn("ده", stop)


class TestDialectCleaner(unittest.TestCase):
    def setUp(self):
        self.egy_clean = pp.make_cleaner(EGY_CFG)
        self.msa_clean = pp.make_cleaner(MSA_CFG)

    def test_strips_html_urls_diacritics_digits_and_elongation(self):
        raw = "<p>بَرْنَامَجٌ راااائع جِداً!! https://example.com 2026</p>"
        cleaned = self.msa_clean(raw)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("2026", cleaned)
        self.assertIn("رائع", cleaned)

    def test_preserves_emojis_as_tokens_only_in_egyptian_pipeline(self):
        text = "تطبيق جامد جدا 😍👍"
        self.assertEqual(self.egy_clean(text), "تطبيق جامد جدا emohvmgt emohvkkt")
        self.assertEqual(self.msa_clean(text), "تطبيق جامد جدا")

    def test_handles_negation_circumfix_and_dialect_prefixes(self):
        text = "التطبيق مبيفتحش خالص ومفيش حد بيرد عليا"
        self.assertEqual(self.egy_clean(text), "تطبيق مش يفتح خالص مفيش بيرد عليا")

    def test_normalizes_dialect_lexicon_variants(self):
        self.assertEqual(self.egy_clean("عاوزين اكل حلو كتيير اوي"), "عايز اكل حلو كتير اوي")
        self.assertEqual(self.egy_clean("الاكل حلو اوي والتوصيل سريع تسلم ايديكوا"),
                         "اكل حلو اوي توصيل سريع تسلم ايديكوا")

    def test_handles_empty_or_punctuation_only_input(self):
        self.assertEqual(self.egy_clean(""), "")
        self.assertEqual(self.egy_clean("   ... 123 !؟  "), "")


if __name__ == "__main__":
    unittest.main()
