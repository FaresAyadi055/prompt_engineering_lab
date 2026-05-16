import re, string

def normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    return re.sub(r"\s+", " ", text)

def is_correct(predicted: str, gold) -> bool:
    if isinstance(gold, list):
        return any(normalise(g) in normalise(predicted) for g in gold)
    return normalise(gold) in normalise(predicted)
