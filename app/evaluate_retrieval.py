"""
Retrieval evaluation harness for ReviewLens.

Compares the baseline dense-only vector search (VectorEngine.search_reviews) against
the hybrid retrieval pipeline (VectorEngine.hybrid_search: BM25 + dense fusion via
Reciprocal Rank Fusion + cross-encoder reranking) using Precision@k and Mean
Reciprocal Rank (MRR) on a small labeled query set.

Ground-truth relevance is defined via keyword membership (weak supervision): a review
counts as relevant to a query if it contains that query's defining keyword(s). This is
a standard, cheap substitute for hand-annotated relevance judgments when no labeled IR
dataset is available - the same idea behind distant supervision in IR/NLP.

By default this script is self-contained: it runs against a small synthetic review set
embedded below, so it does not require the (gitignored) Kaggle dataset to execute - a
fast sanity check that the fusion/reranking pipeline works at all.

Pass --real to instead evaluate against the actual indexed corpus (data/analyzed_reviews.csv
+ the production Chroma index), with a larger 22-query set, three cutoffs (k=3/5/10), nDCG@k
in addition to Precision@k/MRR, and a bootstrap confidence interval on the lift - this is the
number that actually matters for judging whether hybrid retrieval helps in practice; the
synthetic default is just a quick smoke test.

Usage:
    python app/evaluate_retrieval.py [--fresh]     # fast synthetic sanity check (default)
    python app/evaluate_retrieval.py --real        # full real-corpus evaluation
"""
import argparse
import json
import math
import os
import random
import shutil

import mlflow
import pandas as pd

from config import ANALYZED_DATA_PATH, CHROMA_DB_PATH, EVAL_RESULTS_PATH, FINAL_TOP_K
from vector_engine import VectorEngine

SYNTHETIC_REVIEWS = [
    # sizing / fit
    {"full_text": "This dress runs very small, I had to size up two sizes to get it to fit.", "Rating": 3, "Department Name": "Dresses"},
    {"full_text": "The fit was perfect, true to size and comfortable all day.", "Rating": 5, "Department Name": "Dresses"},
    {"full_text": "Way too tight around the shoulders, definitely runs small.", "Rating": 2, "Department Name": "Tops"},
    {"full_text": "Loved the fabric but the sizing chart is completely wrong, ordered a large and it fit like a small.", "Rating": 3, "Department Name": "Tops"},
    # fabric quality
    {"full_text": "The fabric feels cheap and see-through, not worth the price.", "Rating": 2, "Department Name": "Tops"},
    {"full_text": "Beautiful high quality fabric, soft and thick, holds up well after washing.", "Rating": 5, "Department Name": "Knits"},
    {"full_text": "Material pilled after one wash, very disappointed in the fabric quality.", "Rating": 2, "Department Name": "Knits"},
    # stitching / zipper defects
    {"full_text": "The zipper broke the first time I wore it, poor stitching overall.", "Rating": 1, "Department Name": "Bottoms"},
    {"full_text": "Great construction, the seams and stitching are very sturdy.", "Rating": 5, "Department Name": "Bottoms"},
    {"full_text": "A loose thread unraveled the hem within a week, bad stitching.", "Rating": 2, "Department Name": "Bottoms"},
    # color mismatch
    {"full_text": "The color in person is nothing like the photo online, very misleading.", "Rating": 2, "Department Name": "Dresses"},
    {"full_text": "Color was exactly as pictured, gorgeous deep blue.", "Rating": 5, "Department Name": "Dresses"},
    {"full_text": "Ordered navy but received a washed out grayish color, color mismatch.", "Rating": 2, "Department Name": "Tops"},
    # shipping / delivery
    {"full_text": "Delivery took over three weeks, way too slow shipping.", "Rating": 3, "Department Name": "Intimates"},
    {"full_text": "Arrived fast, shipping was quick and packaging was neat.", "Rating": 5, "Department Name": "Intimates"},
    {"full_text": "Package arrived damaged, shipping box was crushed.", "Rating": 2, "Department Name": "Intimates"},
    # neutral / distractor reviews with no strong signal on any category above
    {"full_text": "Cute top, would recommend for casual wear.", "Rating": 4, "Department Name": "Tops"},
    {"full_text": "Not what I expected but still keeping it because of the price.", "Rating": 3, "Department Name": "Dresses"},
    {"full_text": "This is my new favorite piece, wear it constantly.", "Rating": 5, "Department Name": "Knits"},
    {"full_text": "Standard pair of pants, nothing special either way.", "Rating": 3, "Department Name": "Bottoms"},
]

EVAL_QUERIES = [
    {"query": "sizing and fit issues", "keywords": ["small", "size", "sizing", "fit", "tight"]},
    {"query": "fabric quality problems", "keywords": ["fabric", "material", "pilled", "thick", "cheap"]},
    {"query": "zipper or stitching defects", "keywords": ["zipper", "stitching", "seam", "thread", "hem"]},
    {"query": "color does not match the photo", "keywords": ["color", "photo", "pictured"]},
    {"query": "slow or damaged shipping", "keywords": ["shipping", "delivery", "package", "arrived"]},
]


def label_relevant(reviews, keywords):
    """Weak-supervision relevance labels: a review is relevant if it contains one of the query's keywords."""
    return {
        i for i, r in enumerate(reviews)
        if any(kw in r["full_text"].lower() for kw in keywords)
    }


def precision_at_k(retrieved_ids, relevant_ids, k):
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if int(doc_id) in relevant_ids)
    return hits / len(top_k)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if int(doc_id) in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    """Same relevance definition as precision_at_k/reciprocal_rank, but rewards putting
    relevant results *earlier* in the list, not just anywhere in the top-k."""
    top_k = retrieved_ids[:k]
    dcg = sum((1.0 if int(doc_id) in relevant_ids else 0.0) / math.log2(i + 2) for i, doc_id in enumerate(top_k))
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# --- Real-corpus evaluation (--real): 22 queries spanning the topics customers actually
# write about (sizing, fabric, defects, shipping, price, comfort, style, returns), scored
# against the full real dataset instead of the 20-review synthetic set above.
REAL_CORPUS_K_VALUES = [3, 5, 10]
REAL_CORPUS_QUERIES = [
    {"query": "sizing and fit issues", "keywords": ["too small", "too large", "runs small", "runs large", "sizing", "size up", "size down", "tight fit", "loose fit"]},
    {"query": "fabric quality problems", "keywords": ["fabric", "material quality", "cheap material", "pilled", "pilling", "see-through", "sheer fabric"]},
    {"query": "zipper or stitching defects", "keywords": ["zipper broke", "zipper", "stitching", "seam", "loose thread", "hem came", "button fell"]},
    {"query": "color does not match the photo", "keywords": ["color in person", "color was", "not the color", "different color", "color mismatch"]},
    {"query": "shipping and delivery problems", "keywords": ["shipping was", "delivery", "arrived damaged", "package arrived", "took weeks"]},
    {"query": "itchy or irritating fabric", "keywords": ["itchy", "itch", "scratchy", "irritating fabric"]},
    {"query": "runs small need to size up", "keywords": ["runs small", "sized up", "size up", "ordered a size up"]},
    {"query": "flattering and stylish design", "keywords": ["flattering", "gorgeous", "so cute", "beautiful dress", "stylish"]},
    {"query": "poor value for the price", "keywords": ["overpriced", "not worth the price", "too expensive for", "waste of money"]},
    {"query": "returned the item", "keywords": ["returned it", "sent it back", "returning this", "had to return"]},
    {"query": "true to size and comfortable", "keywords": ["true to size", "tts", "comfortable and", "comfy"]},
    {"query": "length too short", "keywords": ["too short", "shorter than expected", "cropped more than"]},
    {"query": "runs large need to size down", "keywords": ["runs large", "sized down", "size down", "too big", "too loose"]},
    {"query": "comfortable for everyday wear", "keywords": ["comfortable for everyday", "everyday wear", "wear all day", "all day comfort"]},
    {"query": "poor customer service or returns", "keywords": ["customer service", "return process", "hard to return", "no response"]},
    {"query": "great value for the price", "keywords": ["great value", "worth the price", "affordable", "reasonably priced"]},
    {"query": "warm and cozy for winter", "keywords": ["warm", "cozy", "keeps me warm", "winter"]},
    {"query": "breathable and lightweight for summer", "keywords": ["breathable", "lightweight", "summer", "keeps me cool"]},
    {"query": "versatile for dressing up or down", "keywords": ["versatile", "dress up or down", "casual or dressy"]},
    {"query": "would definitely recommend this product", "keywords": ["highly recommend", "definitely recommend", "would buy again"]},
    {"query": "packaging arrived damaged or wrinkled", "keywords": ["packaging", "wrinkled", "arrived damaged", "poorly packaged"]},
    {"query": "inconsistent sizing across products", "keywords": ["inconsistent sizing", "runs differently", "sizing varies", "sizing is inconsistent"]},
]


def label_relevant_real(df, keywords):
    # Returns ints, not strings: precision_at_k/reciprocal_rank/ndcg_at_k all do
    # `int(doc_id) in relevant_ids` (written for the synthetic set's integer indices),
    # so relevant_ids has to be an int set here too or every membership test silently
    # fails (int 42 is never in {"42"}) - this was a real bug, caught by a 0.0-everywhere
    # result rather than assumed away.
    text = df["full_text"].str.lower()
    mask = pd.Series(False, index=df.index)
    for kw in keywords:
        mask = mask | text.str.contains(kw, regex=False)
    return set(df.index[mask])


def bootstrap_ci(per_query, k, n_boot=10000, seed=42):
    """95% bootstrap CI on the relative Precision@k lift, resampling queries with
    replacement - answers 'how much does the exact lift number depend on which queries
    happened to be picked' rather than reporting a single point estimate as if exact."""
    rng = random.Random(seed)
    n = len(per_query)
    key = f"dense_p@{k}"
    missing = [q["query"] for q in per_query if key not in q]
    if missing:
        raise KeyError(f"{key} missing from per_query rows: {missing}")
    lifts = []
    for _ in range(n_boot):
        sample = [rng.choice(per_query) for _ in range(n)]
        dense_mean = sum(q[f"dense_p@{k}"] for q in sample) / n
        hybrid_mean = sum(q[f"hybrid_p@{k}"] for q in sample) / n
        if dense_mean > 0:
            lifts.append((hybrid_mean - dense_mean) / dense_mean * 100)
    if not lifts:
        print(f"WARNING: bootstrap_ci(k={k}) got 0 usable resamples out of {n_boot} "
              f"(all had dense_mean<=0) - dense_p@{k} values were: "
              f"{[round(q[key], 3) for q in per_query]}")
        return None, None
    lifts.sort()
    lo_idx = min(len(lifts) - 1, int(0.025 * len(lifts)))
    hi_idx = min(len(lifts) - 1, int(0.975 * len(lifts)))
    return lifts[lo_idx], lifts[hi_idx]


def run_real_corpus_eval(engine):
    df = pd.read_csv(ANALYZED_DATA_PATH)
    per_query = []
    results = {"dense_only": {k: [] for k in REAL_CORPUS_K_VALUES}, "hybrid_reranked": {k: [] for k in REAL_CORPUS_K_VALUES}}
    ndcg = {"dense_only": {k: [] for k in REAL_CORPUS_K_VALUES}, "hybrid_reranked": {k: [] for k in REAL_CORPUS_K_VALUES}}
    mrr = {"dense_only": [], "hybrid_reranked": []}
    max_k = max(REAL_CORPUS_K_VALUES)

    for case in REAL_CORPUS_QUERIES:
        relevant_ids = label_relevant_real(df, case["keywords"])
        dense_ids = engine.search_reviews(case["query"], n_results=max_k)["ids"][0]
        hybrid_ids = engine.hybrid_search(case["query"], n_results=max_k)["ids"][0]

        row = {"query": case["query"], "n_relevant_in_corpus": len(relevant_ids)}
        for k in REAL_CORPUS_K_VALUES:
            dp, hp = precision_at_k(dense_ids, relevant_ids, k), precision_at_k(hybrid_ids, relevant_ids, k)
            results["dense_only"][k].append(dp)
            results["hybrid_reranked"][k].append(hp)
            row[f"dense_p@{k}"], row[f"hybrid_p@{k}"] = dp, hp
            dn, hn = ndcg_at_k(dense_ids, relevant_ids, k), ndcg_at_k(hybrid_ids, relevant_ids, k)
            ndcg["dense_only"][k].append(dn)
            ndcg["hybrid_reranked"][k].append(hn)

        mrr["dense_only"].append(reciprocal_rank(dense_ids, relevant_ids))
        mrr["hybrid_reranked"].append(reciprocal_rank(hybrid_ids, relevant_ids))
        per_query.append(row)

    summary = {"corpus_size": len(df), "num_queries": len(REAL_CORPUS_QUERIES), "k_values": REAL_CORPUS_K_VALUES}
    for method in ["dense_only", "hybrid_reranked"]:
        summary[method] = {
            "precision_at_k": {k: sum(results[method][k]) / len(results[method][k]) for k in REAL_CORPUS_K_VALUES},
            "ndcg_at_k": {k: sum(ndcg[method][k]) / len(ndcg[method][k]) for k in REAL_CORPUS_K_VALUES},
            "mrr": sum(mrr[method]) / len(mrr[method]),
        }
    summary["ci_95_precision_lift"] = {k: bootstrap_ci(per_query, k) for k in REAL_CORPUS_K_VALUES}
    summary["per_query"] = per_query
    return summary


def run_eval(engine, k=FINAL_TOP_K):
    dense_precisions, dense_rrs = [], []
    hybrid_precisions, hybrid_rrs = [], []
    per_query = []

    for case in EVAL_QUERIES:
        relevant_ids = label_relevant(SYNTHETIC_REVIEWS, case["keywords"])

        dense_res = engine.search_reviews(case["query"], n_results=k)
        dense_ids = dense_res["ids"][0]
        d_p = precision_at_k(dense_ids, relevant_ids, k)
        d_rr = reciprocal_rank(dense_ids, relevant_ids)
        dense_precisions.append(d_p)
        dense_rrs.append(d_rr)

        hybrid_res = engine.hybrid_search(case["query"], n_results=k)
        hybrid_ids = hybrid_res["ids"][0]
        h_p = precision_at_k(hybrid_ids, relevant_ids, k)
        h_rr = reciprocal_rank(hybrid_ids, relevant_ids)
        hybrid_precisions.append(h_p)
        hybrid_rrs.append(h_rr)

        per_query.append({
            "query": case["query"],
            "dense_precision_at_k": d_p,
            "dense_rr": d_rr,
            "hybrid_precision_at_k": h_p,
            "hybrid_rr": h_rr,
        })

    return {
        "k": k,
        "num_queries": len(EVAL_QUERIES),
        "dense_only": {
            "precision_at_k": sum(dense_precisions) / len(dense_precisions),
            "mrr": sum(dense_rrs) / len(dense_rrs),
        },
        "hybrid_reranked": {
            "precision_at_k": sum(hybrid_precisions) / len(hybrid_precisions),
            "mrr": sum(hybrid_rrs) / len(hybrid_rrs),
        },
        "per_query": per_query,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate dense-only vs hybrid+reranked retrieval.")
    parser.add_argument("--db-path", default="./chroma_db_eval",
                         help="Scratch Chroma DB path used only for the synthetic eval run (kept separate from the production index). Ignored with --real.")
    parser.add_argument("--fresh", action="store_true", help="Wipe and rebuild the eval index before scoring (synthetic mode only).")
    parser.add_argument("--real", action="store_true",
                         help="Evaluate against the real corpus (data/analyzed_reviews.csv + the production Chroma index) "
                              "with a 22-query set, k=3/5/10, nDCG, and a bootstrap CI - requires nlp_run_pipeline.py --full "
                              "and vector_engine.py to have been run first.")
    args = parser.parse_args()

    if args.real:
        if not os.path.exists(ANALYZED_DATA_PATH):
            raise SystemExit(f"{ANALYZED_DATA_PATH} not found - run nlp_run_pipeline.py --full first.")
        engine = VectorEngine(db_path=CHROMA_DB_PATH)
        results = run_real_corpus_eval(engine)

        print(f"Real corpus: {results['corpus_size']} reviews, {results['num_queries']} queries\n")
        for k in REAL_CORPUS_K_VALUES:
            dp = results["dense_only"]["precision_at_k"][k]
            hp = results["hybrid_reranked"]["precision_at_k"][k]
            lo, hi = results["ci_95_precision_lift"][k]
            lift = (hp - dp) / dp * 100 if dp > 0 else float("inf")
            ci_str = f"[{lo:+.1f}%, {hi:+.1f}%]" if lo is not None else "[unavailable]"
            print(f"Precision@{k}: dense={dp:.3f}  hybrid={hp:.3f}  lift={lift:+.1f}%  (95% CI {ci_str})")
        print(f"MRR: dense={results['dense_only']['mrr']:.3f}  hybrid={results['hybrid_reranked']['mrr']:.3f}")

        real_results_path = EVAL_RESULTS_PATH.replace(".json", "_real_corpus.json")
        os.makedirs(os.path.dirname(real_results_path), exist_ok=True)
        with open(real_results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {real_results_path}")

        mlflow.set_experiment("reviewlens_retrieval_eval_real")
        with mlflow.start_run():
            mlflow.log_param("num_queries", results["num_queries"])
            mlflow.log_param("corpus_size", results["corpus_size"])
            for k in REAL_CORPUS_K_VALUES:
                # MLflow metric names reject "@" - alphanumerics/underscore/dash/period/space/slash only.
                mlflow.log_metric(f"dense_p_at_{k}", results["dense_only"]["precision_at_k"][k])
                mlflow.log_metric(f"hybrid_p_at_{k}", results["hybrid_reranked"]["precision_at_k"][k])
            mlflow.log_artifact(real_results_path)
        return

    if args.fresh and os.path.exists(args.db_path):
        shutil.rmtree(args.db_path)

    engine = VectorEngine(db_path=args.db_path)

    df = pd.DataFrame(SYNTHETIC_REVIEWS)
    df["sentiment_label"] = "neutral"
    df["consistency_score"] = 0.5
    df["is_shouting"] = False
    df["is_intense"] = False
    # Synthetic set has no real SKU/class data - fill with placeholders so the schema matches
    # what upsert_reviews() expects from the real analyzed_reviews.csv.
    df["Clothing ID"] = range(len(df))
    df["Class Name"] = df["Department Name"]
    engine.upsert_reviews(df)

    results = run_eval(engine)
    print(json.dumps(results, indent=2))

    dense_p = results["dense_only"]["precision_at_k"]
    hybrid_p = results["hybrid_reranked"]["precision_at_k"]
    lift = (hybrid_p - dense_p) / dense_p * 100 if dense_p > 0 else float("inf")
    print(f"\nPrecision@{results['k']}: dense-only={dense_p:.2f}  hybrid+reranked={hybrid_p:.2f}  (lift={lift:+.1f}%)")
    print(f"MRR:          dense-only={results['dense_only']['mrr']:.2f}  hybrid+reranked={results['hybrid_reranked']['mrr']:.2f}")

    os.makedirs(os.path.dirname(EVAL_RESULTS_PATH), exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    mlflow.set_experiment("reviewlens_retrieval_eval")
    with mlflow.start_run():
        mlflow.log_param("k", results["k"])
        mlflow.log_param("num_queries", results["num_queries"])
        mlflow.log_metric("dense_precision_at_k", dense_p)
        mlflow.log_metric("dense_mrr", results["dense_only"]["mrr"])
        mlflow.log_metric("hybrid_precision_at_k", hybrid_p)
        mlflow.log_metric("hybrid_mrr", results["hybrid_reranked"]["mrr"])
        mlflow.log_artifact(EVAL_RESULTS_PATH)


if __name__ == "__main__":
    main()
