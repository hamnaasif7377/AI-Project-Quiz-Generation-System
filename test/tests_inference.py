"""
test_inference.py
-----------------
Unit tests for QuizGenius AI inference functions.
Tests Model A and Model B core functionality.

Usage:
    python tests/test_inference.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import unittest

# ── Sample article for testing ────────────────────────────────
SAMPLE_ARTICLE = (
    "Reading is one of the most valuable habits a person can develop. "
    "It improves knowledge, increases vocabulary, and strengthens the mind. "
    "People who read regularly often become better thinkers and communicators. "
    "Students who read daily usually perform better in school. "
    "Libraries and online resources make reading accessible to almost everyone."
)

# ── Load models once for all tests ───────────────────────────
MODEL       = joblib.load("models/model_a/traditional/best_model.pkl")
VECTORIZER  = joblib.load("models/model_a/traditional/vectorizer.pkl")
DIST_LR     = joblib.load("models/model_b/traditional/distractor_lr.pkl")
HINT_SCORER = joblib.load("models/model_b/traditional/hint_scorer.pkl")


class TestQuestionGeneration(unittest.TestCase):
    """Tests for generate_question_from_article()"""

    def test_returns_tuple(self):
        """Should return a (question, answer) tuple"""
        from ui.app import generate_question_from_article
        result = generate_question_from_article(SAMPLE_ARTICLE)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_question_not_none(self):
        """Should generate a valid question from a proper article"""
        from ui.app import generate_question_from_article
        question, answer = generate_question_from_article(SAMPLE_ARTICLE)
        self.assertIsNotNone(question)
        self.assertIsNotNone(answer)

    def test_question_contains_blank(self):
        """Generated question should contain '_____'"""
        from ui.app import generate_question_from_article
        question, _ = generate_question_from_article(SAMPLE_ARTICLE)
        self.assertIn("_____", question)

    def test_answer_is_single_word(self):
        """Answer should be a single word"""
        from ui.app import generate_question_from_article
        _, answer = generate_question_from_article(SAMPLE_ARTICLE)
        self.assertEqual(len(answer.split()), 1)

    def test_short_article_returns_none(self):
        """Very short article should return None, None"""
        from ui.app import generate_question_from_article
        question, answer = generate_question_from_article("Hi.")
        self.assertIsNone(question)
        self.assertIsNone(answer)


class TestAnswerVerification(unittest.TestCase):
    """Tests for answer checking logic"""

    def test_correct_answer_returns_1(self):
        """Selecting correct answer should return 1"""
        user_ans    = "knowledge"
        correct_ans = "knowledge"
        result = 1 if user_ans.strip().lower() == correct_ans.strip().lower() else 0
        self.assertEqual(result, 1)

    def test_wrong_answer_returns_0(self):
        """Selecting wrong answer should return 0"""
        user_ans    = "improve"
        correct_ans = "knowledge"
        result = 1 if user_ans.strip().lower() == correct_ans.strip().lower() else 0
        self.assertEqual(result, 0)

    def test_case_insensitive(self):
        """Answer checking should be case insensitive"""
        user_ans    = "Knowledge"
        correct_ans = "knowledge"
        result = 1 if user_ans.strip().lower() == correct_ans.strip().lower() else 0
        self.assertEqual(result, 1)


class TestDistractorGeneration(unittest.TestCase):
    """Tests for generate_distractors()"""

    def test_returns_3_distractors(self):
        """Should return exactly 3 distractors"""
        from ui.app import generate_distractors
        distractors = generate_distractors(
            SAMPLE_ARTICLE,
            "Fill in the blank: Reading is one of the most _____ habits",
            "valuable"
        )
        self.assertEqual(len(distractors), 3)

    def test_correct_answer_not_in_distractors(self):
        """Correct answer should not appear in distractors"""
        from ui.app import generate_distractors
        correct = "valuable"
        distractors = generate_distractors(
            SAMPLE_ARTICLE,
            "Fill in the blank: Reading is one of the most _____ habits",
            correct
        )
        self.assertNotIn(correct.lower(), [d.lower() for d in distractors])

    def test_distractors_are_strings(self):
        """All distractors should be strings"""
        from ui.app import generate_distractors
        distractors = generate_distractors(
            SAMPLE_ARTICLE,
            "Fill in the blank: Reading is one of the most _____ habits",
            "valuable"
        )
        for d in distractors:
            self.assertIsInstance(d, str)


class TestHintGeneration(unittest.TestCase):
    """Tests for generate_hints()"""

    def test_returns_3_hints(self):
        """Should return exactly 3 hints"""
        from ui.app import generate_hints
        hints = generate_hints(
            SAMPLE_ARTICLE,
            "Fill in the blank: It _____ knowledge",
            "improves"
        )
        self.assertEqual(len(hints), 3)

    def test_hints_are_strings(self):
        """All hints should be non-empty strings"""
        from ui.app import generate_hints
        hints = generate_hints(
            SAMPLE_ARTICLE,
            "Fill in the blank: It _____ knowledge",
            "improves"
        )
        for h in hints:
            self.assertIsInstance(h, str)
            self.assertGreater(len(h), 0)

    def test_hint3_contains_blank(self):
        """Hint 3 should have the answer blanked out with [ ? ]"""
        from ui.app import generate_hints
        hints = generate_hints(
            SAMPLE_ARTICLE,
            "Fill in the blank: It _____ knowledge",
            "improves"
        )
        self.assertIn("[ ? ]", hints[2])


class TestModelLoading(unittest.TestCase):
    """Tests that all model files load correctly"""

    def test_best_model_loaded(self):
        """best_model.pkl should load without error"""
        self.assertIsNotNone(MODEL)

    def test_vectorizer_loaded(self):
        """vectorizer.pkl should load without error"""
        self.assertIsNotNone(VECTORIZER)

    def test_distractor_lr_loaded(self):
        """distractor_lr.pkl should load without error"""
        self.assertIsNotNone(DIST_LR)

    def test_hint_scorer_loaded(self):
        """hint_scorer.pkl should load without error"""
        self.assertIsNotNone(HINT_SCORER)

    def test_vectorizer_can_transform(self):
        """Vectorizer should be able to transform text"""
        result = VECTORIZER.transform(["reading comprehension test"])
        self.assertIsNotNone(result)


if __name__ == "__main__":
    print("=== Running QuizGenius AI Unit Tests ===\n")
    unittest.main(verbosity=2)