"""
Generation-quality check for RAGEngine.generate_report() - complements evaluate_retrieval.py,
which only measures whether the *right reviews* get found, not whether the *generated report*
is trustworthy.

Method (deliberately simple - no ragas, no second LLM-as-judge call, single model only):
the report prompt (see rag_engine.py) already requires the LLM to cite direct quotes as
evidence for every claim. So faithfulness is checked programmatically: extract every quoted
string from the generated report, and verify it actually appears (near-verbatim) in the real
reviews that were retrieved and passed as context. A quote that can't be traced back to the
source context is a hallucination signal. This costs ~1 Groq call per question, so a dozen
questions stays far under a free-tier daily budget.

Usage:
    python app/evaluate_generation.py
"""
import json
import re
from difflib import SequenceMatcher

from rag_engine import RAGEngine
from config import RAG_CONTEXT_TOP_K

QUESTIONS = [
    "What are the main complaints about sizing and fit?",
    "What do customers say about fabric quality problems?",
    "Are there any complaints about zippers or stitching?",
    "Do customers mention the color not matching the photo?",
    "What issues do customers report with shipping or delivery?",
    "What do customers say about itchy or uncomfortable fabric?",
    "What are common complaints about items running small?",
    "What do customers love about the design and style?",
    "Do customers feel the products are overpriced?",
    "Why do customers return items?",
    "What do customers say about true-to-size comfortable fits?",
    "Do customers complain about garment length?",
]

QUOTE_RE = re.compile(r'"([^"]{8,300})"|“([^”]{8,300})”')
GROUNDING_THRESHOLD = 0.85  # fuzzy-match ratio above which a quote counts as "verifiably grounded"


def extract_quotes(report_text):
    quotes = []
    for m in QUOTE_RE.finditer(report_text):
        q = (m.group(1) or m.group(2) or "").strip()
        if q:
            quotes.append(q)
    return quotes


def best_match_ratio(quote, context_text):
    """Exact substring match first; fuzzy sliding-window match as a fallback so minor
    whitespace/case differences don't count as hallucinations."""
    quote_norm, context_norm = quote.lower().strip(), context_text.lower()
    if quote_norm in context_norm:
        return 1.0
    best, window = 0.0, len(quote_norm)
    step = max(1, window // 2)
    for i in range(0, max(1, len(context_norm) - window), step):
        ratio = SequenceMatcher(None, quote_norm, context_norm[i:i + window]).ratio()
        best = max(best, ratio)
    return best


def main():
    rag = RAGEngine()
    results = []

    for i, question in enumerate(QUESTIONS, 1):
        print(f"[{i}/{len(QUESTIONS)}] {question}")
        # Reproduce the exact context RAGEngine used, to check quotes against it
        # (hybrid_search is deterministic given the same query against a static index).
        search_results = rag.v_engine.hybrid_search(question, n_results=RAG_CONTEXT_TOP_K)
        context = "\n".join(search_results["documents"][0])

        report = rag.generate_report(question)
        quotes = extract_quotes(report)
        scores = [best_match_ratio(q, context) for q in quotes]
        grounded = sum(1 for s in scores if s >= GROUNDING_THRESHOLD)

        results.append({
            "question": question,
            "num_quotes": len(quotes),
            "num_grounded_quotes": grounded,
            "says_insufficient_data": "INSUFFICIENT DATA" in report.upper(),
        })
        print(f"   quotes={len(quotes)} grounded={grounded}")

    total_quotes = sum(r["num_quotes"] for r in results)
    total_grounded = sum(r["num_grounded_quotes"] for r in results)

    summary = {
        "num_questions": len(QUESTIONS),
        "total_quotes_extracted": total_quotes,
        "total_grounded_quotes": total_grounded,
        "overall_grounding_rate": total_grounded / total_quotes if total_quotes else None,
        "reports_with_at_least_one_quote": sum(1 for r in results if r["num_quotes"] > 0),
        "avg_quotes_per_report": total_quotes / len(QUESTIONS),
        "per_question": results,
    }

    print("\n" + "=" * 60)
    print(f"Reports with >=1 evidence quote: {summary['reports_with_at_least_one_quote']}/{len(QUESTIONS)}")
    print(f"Grounding rate: {summary['overall_grounding_rate']*100:.1f}% ({total_grounded}/{total_quotes} quotes)")
    print("=" * 60)

    with open("data/generation_faithfulness_check.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved data/generation_faithfulness_check.json")


if __name__ == "__main__":
    main()
