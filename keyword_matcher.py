"""
keyword_matcher.py -- the keyword FAQ matcher described in the paper.

This is the matching logic of find_faq_answer() from the chatbot's Flask app, with the FAQ list
passed in as an argument instead of read from a global. The thresholds (0.70 and 0.25) are the
ones used in the evaluation. The knowledge base itself is not released.

faq: list of dicts with "question" and "answer".
"""
import re
from difflib import get_close_matches

WORD_RE = re.compile(r"[A-Za-z0-9']+")

def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _tokens(s: str):
    return [w for w in WORD_RE.findall(_norm(s)) if len(w) > 2]

def _keyword_overlap(a: str, b: str) -> float:
    A, B = set(_tokens(a)), set(_tokens(b))
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def find_faq_answer(user_question: str, faq, cutoff: float = 0.70, min_overlap: float = 0.25):
    valid = [f for f in faq if f.get("question") and f.get("answer")]
    if not valid:
        return None
    uq_norm = _norm(user_question)
    questions = [f["question"] for f in valid]
    qnorm_map = {_norm(q): q for q in questions}
    best = get_close_matches(uq_norm, list(qnorm_map.keys()), n=1, cutoff=cutoff)
    if best:
        match_q = qnorm_map[best[0]]
        return next(f["answer"] for f in valid if f["question"] == match_q)
    overlaps = [(_keyword_overlap(user_question, q), q) for q in questions]
    overlaps.sort(reverse=True, key=lambda x: x[0])
    if overlaps and overlaps[0][0] >= min_overlap:
        match_q = overlaps[0][1]
        return next(f["answer"] for f in valid if f["question"] == match_q)
    return None

if __name__ == "__main__":
    demo = [{"question": "How do I pay my tuition fees?", "answer": "(demo answer)"}]
    print(find_faq_answer("how do i pay my tuition fees", demo))   # matches
    print(find_faq_answer("where is the library", demo))           # None
