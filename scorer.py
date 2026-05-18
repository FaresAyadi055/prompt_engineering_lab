"""
scorer.py — Answer Correctness Scorer
Author: Mohamed Bechir (Student 1) & Fares (Student 3)

Provides text normalisation and answer-correctness checking.
Works for both list-style gold answers (TriviaQA) and
single-string gold answers (MedQA, ARC).

Usage
-----
    from scorer import is_correct

    # Single gold answer (ARC / MedQA)
    is_correct("Paris", "Paris")            # True
    is_correct("paris, France", "Paris")    # True

    # List of aliases (TriviaQA)
    is_correct("The Eiffel Tower", ["Eiffel Tower", "La Tour Eiffel"])  # True
"""

import re
import string


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    """
    Lowercase, strip surrounding whitespace, remove all punctuation,
    and collapse internal whitespace to a single space.

    This matches the SQuAD / TriviaQA evaluation convention so that
    minor surface differences (capitalisation, punctuation) don't
    count as wrong answers.

    Examples
    --------
    normalise("Paris!")          -> "paris"
    normalise("New  York, NY")   -> "new york ny"
    normalise("It's France.")    -> "its france"
    """
    text = text.lower().strip()
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------
def is_correct(predicted: str, gold) -> bool:
    """
    Return True if <predicted> contains any acceptable gold answer.

    Matching strategy: substring containment after normalisation.
    This intentionally permissive approach avoids penalising models
    that give the correct answer embedded in a longer explanation.

    Parameters
    ----------
    predicted : str
        The extracted answer string from the model response.
        Pass an empty string "" when the model abstained.
    gold : str | list[str]
        The gold answer(s).
        - str  — used for MedQA and ARC (single correct option).
        - list — used for TriviaQA (multiple acceptable aliases).

    Returns
    -------
    bool
        True if any gold answer is found inside the normalised prediction.
    """
    # An abstention (empty prediction) is always wrong
    if not predicted:
        return False

    norm_pred = normalise(predicted)

    if isinstance(gold, list):
        return any(normalise(g) in norm_pred for g in gold if g)
    else:
        return normalise(gold) in norm_pred


# ---------------------------------------------------------------------------
# Batch scorer — convenience wrapper for use in build_results.py
# ---------------------------------------------------------------------------
def score_batch(predictions: list[str], golds: list) -> list[bool]:
    """
    Score a list of (prediction, gold) pairs in one call.

    Parameters
    ----------
    predictions : list[str]
        Model-extracted answers, one per question.
    golds : list[str | list[str]]
        Gold answers aligned with predictions.

    Returns
    -------
    list[bool]
        Correctness flag for each pair.
    """
    if len(predictions) != len(golds):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs "
            f"{len(golds)} gold answers."
        )
    return [is_correct(pred, gold) for pred, gold in zip(predictions, golds)]


# ---------------------------------------------------------------------------
# Smoke-test — run directly to validate against 50 hand-checked examples
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Inline unit tests (replace with your 50 hand-checked examples per
    # dataset before committing the validated results).
    # -----------------------------------------------------------------------
    UNIT_TESTS = [
        # (predicted, gold, expected_result, description)

        # --- TriviaQA-style (list gold) ---
        ("Paris",           ["Paris", "Paris, France"], True,  "exact match in list"),
        ("paris!",          ["Paris"],                  True,  "punctuation ignored"),
        ("PARIS",           ["Paris"],                  True,  "case insensitive"),
        ("The answer is Paris, France.",
                            ["Paris"],                  True,  "substring match"),
        ("Lyon",            ["Paris"],                  False, "wrong city"),
        ("",                ["Paris"],                  False, "abstention is wrong"),

        # --- MedQA / ARC-style (single string gold) ---
        ("Metformin",       "Metformin",                True,  "exact single answer"),
        ("metformin.",      "Metformin",                True,  "case+punct stripped"),
        ("The best drug is metformin in this case.",
                            "Metformin",                True,  "substring in longer text"),
        ("Insulin",         "Metformin",                False, "wrong drug"),
        ("",                "Metformin",                False, "abstention is wrong"),

        # --- Edge cases ---
        ("I don't know",    "Paris",                    False, "IDK phrase not gold"),
        ("  paris  ",       "Paris",                    True,  "whitespace stripped"),
        ("new york ny",     "New York, NY",             True,  "punct removed from gold too"),
    ]

    passed = 0
    failed = 0
    for pred, gold, expected, desc in UNIT_TESTS:
        result = is_correct(pred, gold)
        status = "PASS" if result == expected else "FAIL"
        if result != expected:
            failed += 1
            print(f"[{status}] {desc!r}")
            print(f"       predicted={pred!r}  gold={gold!r}")
            print(f"       expected={expected}  got={result}")
        else:
            passed += 1

    print(f"\nUnit tests: {passed} passed, {failed} failed out of {len(UNIT_TESTS)} total.")

    if failed == 0:
        print("All checks passed — scorer is ready for the full 15,000-row batch.")
    else:
        print("Fix the failures above before running build_results.py.")
