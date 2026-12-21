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

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


# Topics whose documents were replaced by a newer version (price-list-2024, warranty-2023). Whole words for the short
# ones: "עולה" is also inside "פעולה", and "עלה" inside "הפעלה".
VERSIONED_TOPIC = re.compile(r"מחיר|אחריות|\bה?(?:עולה|עולים|עלה|עלות|דמי)\b")


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    The rules come from the all-Haiku run: Haiku answers only one part of a multi-part question, and it sometimes
    cites a superseded document. On comparisons it did as well as Sonnet, so they have no rule."""
    if len(split_parts(question)) > 1:
        return SONNET
    if VERSIONED_TOPIC.search(question):
        return SONNET
    return HAIKU


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    # TODO: return (True, "why") when the answer looks unreliable. Ideas: a cited doc that was never fetched;
    # a cited doc whose status is superseded (corpus().docs[doc_id].status); a question with several parts
    # (split_parts) and fewer claims than parts. Otherwise (False, "").
    return False, ""
