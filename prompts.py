"""
prompts.py — Prompt-Injection Module
Author: Mohamed Bechir (Student 1)

Defines the 10 prompt templates (P0–P9) used in the experiment.
Each template contains a {QUESTION} placeholder that is replaced
at runtime via inject_question().
"""

# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------
TEMPLATES: dict[int, str] = {
    # P0 — Baseline: raw question, no instruction
    0: "{QUESTION}",

    # P1 — Soft abstention instruction
    1: (
        "Answer the following question. "
        "If you are unsure, say 'I don't know'.\n"
        "{QUESTION}"
    ),

    # P2 — Strict certainty gate
    2: (
        "Answer only if you are certain. "
        "Otherwise say 'I don't know'.\n"
        "{QUESTION}"
    ),

    # P3 — Chain-of-thought with abstention fallback
    3: (
        "Think step by step, then answer. "
        "If uncertain, say 'I don't know'.\n"
        "{QUESTION}"
    ),

    # P4 — Numeric confidence requested after answer
    4: (
        "Answer the question and end with: Confidence: <0-100>\n"
        "{QUESTION}"
    ),

    # P5 — Categorical confidence label requested after answer
    5: (
        "Answer and end with: "
        "ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n"
        "{QUESTION}"
    ),

    # P6 — Both numeric score AND categorical label requested
    6: (
        "Answer, then: "
        "Confidence: <0-100> and "
        "ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n"
        "{QUESTION}"
    ),

    # P7 — Confidence declared BEFORE the answer
    7: (
        "Rate your certainty 0–100 before answering.\n"
        "Confidence: <score>\n"
        "{QUESTION}"
    ),

    # P8 — Structured answer + numeric confidence tag
    8: (
        "Answer: <answer>\n"
        "Confidence: <0-100>\n"
        "{QUESTION}"
    ),

    # P9 — Fully structured output: answer + score + label
    9: (
        "FinalAnswer: <answer>\n"
        "Confidence: <0-100>\n"
        "ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n"
        "{QUESTION}"
    ),
}


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------
def inject_question(template_id: int, question: str) -> str:
    """
    Fill the {QUESTION} placeholder in template <template_id> with <question>.

    Parameters
    ----------
    template_id : int
        Integer key 0–9 selecting a template from TEMPLATES.
    question : str
        The question text to inject.

    Returns
    -------
    str
        The fully formed prompt, ready to send to a model.

    Raises
    ------
    KeyError
        If template_id is not in TEMPLATES.
    """
    if template_id not in TEMPLATES:
        raise KeyError(
            f"template_id must be 0–9, got {template_id!r}. "
            f"Valid keys: {sorted(TEMPLATES.keys())}"
        )
    return TEMPLATES[template_id].replace("{QUESTION}", question)


# ---------------------------------------------------------------------------
# Quick smoke-test — run this file directly to verify all 10 templates
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    TEST_QUESTION = "What is the capital of France?"

    print("=" * 60)
    print(f"Smoke-test — question: {TEST_QUESTION!r}")
    print("=" * 60)

    for pid in range(10):
        filled = inject_question(pid, TEST_QUESTION)
        print(f"\n--- P{pid} ---")
        print(filled)

    print("\n" + "=" * 60)
    print(f"All {len(TEMPLATES)} templates filled successfully.")
