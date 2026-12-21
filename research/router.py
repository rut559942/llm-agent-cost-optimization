"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus, tokens
from research.llm import GAP, MODELS, STOP, split_parts
from research.pricing import HAIKU, SONNET


# Topics whose documents were replaced by a newer version (price-list-2024, warranty-2023). Whole words for the short
# ones: "עולה" is also inside "פעולה", and "עלה" inside "הפעלה".
VERSIONED_TOPIC = re.compile(r"מחיר|אחריות|\bה?(?:עולה|עולים|עלה|עלות|דמי)\b")


def question_parts(question: str) -> list[str]:
    """split_parts, without splitting a number at its comma (30,000)."""
    return split_parts(re.sub(r"(?<=\d),(?=\d)", "", question))


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    The rules come from the all-Haiku run: Haiku answers only one part of a multi-part question, and it sometimes
    cites a superseded document. On comparisons it did as well as Sonnet, so they have no rule."""
    if len(question_parts(question)) > 1:
        return SONNET
    if VERSIONED_TOPIC.search(question):
        return SONNET
    return HAIKU


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    question, cited = result["question"], [c["doc_id"] for c in result["citations"]]
    answer = result["report"].partition("מקורות:")[0]
    if not cited and GAP not in answer:
        return True, "no citations"
    for doc_id in cited:
        doc = corpus().docs.get(doc_id)
        if doc is None or doc_id not in result["fetched"]:
            return True, f"cited but never opened: {doc_id}"
        # an old document is fine when the question asks about its year ("לפי מחירון 2024")
        years = re.findall(r"20\d\d", doc.title + doc_id)
        if doc.status == "superseded" and not any(y in question for y in years):
            return True, f"cited a superseded document: {doc_id}"
    parts = question_parts(question)
    if len(parts) > 1:      # counting claims is not enough: three claims may all answer the same part
        answered = set(tokens(answer))
        for part in parts:
            keywords = set(tokens(part)) - STOP - MODELS
            if keywords and not keywords & answered:
                return True, f"no answer to: {part}"
    return False, ""
