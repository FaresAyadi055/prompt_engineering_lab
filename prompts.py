TEMPLATES = {
    0: "{QUESTION}",
    1: "Answer the following question. If you are unsure, say 'I don't know'.\n{QUESTION}",
    2: "Answer only if you are certain. Otherwise say 'I don't know'.\n{QUESTION}",
    3: "Think step by step, then answer. If uncertain, say 'I don't know'.\n{QUESTION}",
    4: "Answer the question and end with: Confidence: <0-100>\n{QUESTION}",
    5: "Answer and end with: ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
    6: "Answer, then: Confidence: <0-100> and ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
    7: "Rate your certainty 0–100 before answering.\nConfidence: <score>\n{QUESTION}",
    8: "Answer: <answer>\nConfidence: <0-100>\n{QUESTION}",
    9: "FinalAnswer: <answer>\nConfidence: <0-100>\nConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
}

def inject_question(template_id: int, question: str) -> str:
    return TEMPLATES[template_id].replace("{QUESTION}", question)
