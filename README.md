# Feedback Insight Generation : ReviewLens, Hybrid NLP & RAG-Based Customer Intelligence System

I built **Feedback Insight Generation Project** to turn unstructured e-commerce customer feedback into actionable business intelligence. It combines traditional NLP, transformer-based sentiment analysis, and a Large Language Model (LLM) through RAG (Retrieval-Augmented Generation) to surface the specific, evidence-backed root causes behind customer complaints — and to catch the reviews a simple star-rating average quietly misses.

---

## Problem Statement

At scale, reading thousands of daily reviews by hand is impossible, and the usual fallback — the average star rating — is a misleading summary on its own:

- **User bias:** two customers can have wildly different standards for what a "3 star" experience means.
- **Mixed sentiment:** a review can carry a high rating out of habit while the written text describes a real problem ("silent churn").
- **No root cause:** a falling average rating tells you *that* something is wrong, never *why*.

I designed ReviewLens to close that gap in three ways:
1. **Automated root-cause analysis** — identify exactly why a product is failing (e.g., fabric quality vs. sizing), not just that it is.
2. **Anomaly detection** — flag reviews where the star rating and the written sentiment disagree, catching potential fake reviews or quietly dissatisfied customers.
3. **Actionable reporting** — generate evidence-backed, LLM-written action plans a product manager could actually act on, grounded only in real customer text.

---

## The Data

The corpus is the public **Women's E-Commerce Clothing Reviews** dataset — roughly 23,000 real customer reviews, each with:
- Free-text review + title
- A 1–5 star rating
- A binary "would recommend" flag
- Product-level metadata (department, class, division)
- Customer age and a "found helpful" vote count

Two things about this data shaped the whole design: it's heavily skewed toward positive ratings (~77% are 4–5 stars, so the negative class needed deliberate oversampling during model evaluation), and it has **no timestamp** — so trend analysis over time isn't possible with this dataset alone, only point-in-time analysis.

---

## Architecture

```mermaid
flowchart TD
    A["Raw reviews CSV\n(~23K rows)"] --> B["Preprocessing & feature engineering\n(cleaning, percentile-based outlier flags)"]
    B --> C["Sentiment inference\n(RoBERTa transformer)"]
    C --> D["Consistency Score\n(rating vs. sentiment cross-check)"]
    D --> E[("ChromaDB\ndense vector index")]
    D --> F[("BM25\nlexical index")]

    Q["User query + metadata filters"] --> G["Dense search"]
    Q --> H["BM25 search"]
    E --> G
    F --> H
    G --> I["Reciprocal Rank Fusion"]
    H --> I
    I --> J["Cross-encoder reranking"]
    J --> K["Top-k relevant reviews"]
    K --> L["Streamlit dashboard\n(KPIs, anomaly explorer, search)"]
    K --> M["LLM report generation\n(Llama-3.3 via Groq)"]
    M --> N["Structured, evidence-backed report"]
```

**Pipeline, step by step:**
1. **ETL:** I clean the raw data and engineer features, including percentile-based outlier flags for "shouting" (all-caps) and "intensity" (exclamation marks).
2. **Inference:** I run batch sentiment scoring with RoBERTa, tracked through MLflow.
3. **Indexing:** I embed each review into a 384-dim vector (`all-MiniLM-L6-v2`) in ChromaDB, and build a parallel BM25 lexical index — both keyed to the same review IDs, both carrying the same metadata (rating, consistency, department).
4. **Hybrid retrieval:** a query runs against BM25 and dense search in parallel, the two ranked lists are merged with Reciprocal Rank Fusion, and the fused shortlist is reranked by a cross-encoder for a final precision pass.
5. **RAG loop:** the top-k retrieved reviews become grounding context for an LLM prompt, which returns a structured report — root causes, evidence quotes, and a concrete action plan.

---

## Technical Stack

- **Core:** Python 3.9
- **MLOps:** Docker & Docker Compose (containerized for environment parity); MLflow for experiment/metric tracking; GitHub Actions for CI.
- **NLP:** `transformers` (RoBERTa), `scikit-learn`, `Sentence-Transformers`.
- **Retrieval:** `ChromaDB` (dense vector search), `rank_bm25` (lexical search), fused via Reciprocal Rank Fusion, reranked with a cross-encoder.
- **RAG & LLM:** `LangChain`, `Llama-3.3-70B-Versatile` via the `Groq` API.
- **UI:** `Streamlit`.
- **Testing:** `pytest`.

---

## Key Engineering Decisions

### 1. The Consistency Score
Rather than trusting the sentiment model blindly, I engineered a hybrid consistency metric that cross-references the user's star rating against the model's sentiment confidence. If the model detects positive sentiment but the review is 1 star, the score drops toward zero and gets surfaced for audit. When rating and sentiment agree, the score is simply the model's own confidence — this is the mechanism behind the "silent churn"/anomaly detector.

### 2. Percentile-Based Feature Thresholds
I avoided picking arbitrary cutoffs for "shouting" or "intensity." Instead, I used the 10th–90th percentile range of each feature (e.g., uppercase-letter ratio) to define what counts as a statistical outlier for this specific corpus — a cutoff justified by the actual data distribution, not a guess. The raw bound for uppercase ratio came out to ~3.8%; I flag reviews above roughly double that (~7.5%) as "shouting" outliers.

### 3. Model Selection: RoBERTa, and Why I Don't Fully Trust It
I use `cardiffnlp/twitter-roberta-base-sentiment-latest` because it's trained on informal, social-media-style text, which matches the casual tone of customer reviews better than a generic sentiment checkpoint. I tested it against a standard DistilBERT baseline (`distilbert-base-uncased-finetuned-sst-2-english`) on the **2,370 real negative-rated (Rating ≤ 2) reviews** in the actual dataset: DistilBERT's false-positive rate was **17.55%**, RoBERTa's was **19.32%** — close, and not a clean win for either model. So the choice came down to domain fit, not a decisive error-rate advantage.

That residual ~19% error rate is exactly *why* I don't rely on sentiment confidence alone — it's the reason the Consistency Score exists as an independent second check rather than trusting the sentiment model's output directly.

### 4. True Hybrid Retrieval
My first version of "hybrid search" only combined vector similarity with metadata filters — that's filtered semantic search, not real hybrid retrieval. I rebuilt it properly: a dense leg (`all-MiniLM-L6-v2` embeddings against ChromaDB) runs alongside a lexical leg (a `rank_bm25` BM25 index over the same corpus, rebuilt on every upsert since BM25's IDF statistics are corpus-wide). I fuse the two ranked lists with Reciprocal Rank Fusion, which merges by rank position rather than raw score — sidestepping the fact that cosine similarity and BM25 scores live on incomparable scales. The fused candidates then get a final precision pass from a `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder, which scores each (query, review) pair jointly. Metadata filters apply to both legs so they stay consistent with each other.

### 5. A Retrieval Evaluation Harness
I built `app/evaluate_retrieval.py` specifically to check whether hybrid retrieval actually beats a dense-only baseline, rather than assuming it — using Precision@k, nDCG@k, and Mean Reciprocal Rank over labeled query sets (weak-supervision relevance labels via keyword membership, since no hand-annotated IR dataset exists for this corpus). It has two modes:
```bash
python app/evaluate_retrieval.py --fresh   # fast sanity check: 20-review synthetic set, no dataset download needed
python app/evaluate_retrieval.py --real    # full evaluation: real ~22.6K-review corpus, 22 queries, k=3/5/10, nDCG, bootstrap CI
```
Both log to MLflow. The `--real` run is what actually answers "does this help in practice" — see Results below.

### 6. Checking the Generation Step, Not Just Retrieval
Measuring retrieval quality doesn't tell you whether the LLM's final report is trustworthy - it could still invent claims from good evidence. `app/evaluate_generation.py` checks this directly and simply, without pulling in a framework like `ragas`: the report prompt already requires the LLM to cite direct quotes as evidence, so I extract every quoted string from a generated report and verify it's actually traceable back to the real reviews that were retrieved for it. A quote that isn't found in the source context is a hallucination signal.
```bash
python app/evaluate_generation.py
```

---

## Results (measured on the full ~22.6K-review corpus)

I ran the complete pipeline end-to-end on the full dataset — not a sample — to get real numbers instead of estimates:

**Sentiment & anomaly detection (22,640 reviews scored):**
- 79.7% positive · 16.3% negative · 4.0% neutral
- Mean Consistency Score: 0.83
- **1,032 rating/sentiment anomalies flagged (4.6%)** — reviews worth a manual audit

**Retrieval quality, dense-only vs. hybrid+reranked (22 real queries against the full corpus):**

"Lift" below is the **relative** percentage change over the dense-only baseline — `(hybrid − dense) / dense × 100` — not an absolute percentage-point difference, and not measured against BM25-only.

| Metric | Dense-only (baseline) | Hybrid+reranked | Relative lift | 95% bootstrap CI on lift |
|---|---|---|---|---|
| Precision@5 | 0.545 | 0.755 | **+38.3%** | [+18.1%, +71.7%] |
| Precision@10 | 0.477 | 0.686 | **+43.8%** | [+21.0%, +83.1%] |
| nDCG@10 | 0.518 | 0.721 | — | — |
| MRR | 0.758 | 0.870 | +14.8% | — |

The confidence intervals (10,000-resample bootstrap over the 22 queries) are wide — this is a real limitation of a 22-query harness, not hidden. But neither interval crosses zero, so the *direction* of the result (hybrid beats dense) is statistically robust even though the *exact magnitude* has real uncertainty.

**On the anomaly detector's validity:** the 1,032 flagged anomalies are the output of a rule (rating disagrees with sentiment), not validated against any labeled fake-review ground truth. I manually read a random sample of 20 flagged anomalies: ~80–90% show a clear, human-readable contradiction between the star rating and the review's tone (e.g. *"fit like a dream! gorgeous, unique, sexy... rating this 2 stars because it took 20 minutes to put on"*); a minority are borderline (a mild complaint inside an otherwise positive review). That's informal face validity, not a precision metric — formal validation against a labeled dataset is a real open item.

**Generation faithfulness (12 real questions, `app/evaluate_generation.py`):** every metric above is a *retrieval* metric - it says nothing about whether the LLM's written report can be trusted. I checked that separately: across 12 real generated reports, all 12 cited at least one evidence quote (66 quotes total, 5.5/report on average), and **87.9% of those quotes were verifiably traceable back to the actual retrieved reviews** (near-verbatim match). The remaining ~12% weren't confirmed hallucinations so much as paraphrases my exact-match/fuzzy-match check couldn't verify - a stricter or looser matching threshold would move this number, which is itself worth saying if asked. This is a simple, self-built check (not `ragas`, no second LLM-as-judge call) chosen deliberately for being easy to explain end-to-end.

Running this at real scale also surfaced a genuine bug: ChromaDB rejects a single upsert call above its internal batch-size limit, which only appears once the corpus is large enough (invisible on a small sample) — fixed by chunking upserts into batches.

---

## Testing & Evaluation

```bash
# Unit tests (consistency-score logic, RRF fusion, filter building)
pip install -r requirements-dev.txt
pytest

# Retrieval quality: dense-only baseline vs. hybrid+reranked
python app/evaluate_retrieval.py --fresh   # fast synthetic sanity check
python app/evaluate_retrieval.py --real    # full real-corpus evaluation (needs the data pipeline run first)

# Generation faithfulness: are the LLM's cited quotes real? (needs GROQ_API_KEY)
python app/evaluate_generation.py
```

Tests also run automatically on every push via GitHub Actions (`.github/workflows/tests.yml`).

---

## How to Run

1. Download the dataset (Kaggle "Women's E-Commerce Clothing Reviews") into `data/reviews.csv`.
2. Add your `GROQ_API_KEY` to `.env`.
3. `docker-compose up --build` (starts the container; keep it running in one terminal).
4. Build the data pipeline, in a second terminal:
   ```bash
   docker compose exec nlp_app jupyter nbconvert --to notebook --execute app/preprocessing.ipynb
   docker compose exec nlp_app python app/nlp_run_pipeline.py --full   # drop --full for a faster sample run
   docker compose exec nlp_app python app/vector_engine.py             # indexes into ChromaDB + BM25
   ```
5. Open the dashboard at `localhost:8501`.

---

## Limitations & Honest Scope Notes

- **Small corpus:** the full pipeline runs and was evaluated on the complete ~22.6K-review dataset, but production scale (millions of reviews) would need a managed vector DB and batched LLM calls for cost/latency control.
- **No fine-tuning:** every model (RoBERTa, MiniLM, cross-encoder, Llama-3.3) is used off-the-shelf — my engineering contribution is the pipeline design (Consistency Score, percentile thresholding, hybrid retrieval fusion), not model training.
- **No chunking:** I index each review as a single document since reviews are short; this would need to change for longer documents (PDFs, manuals).
- **Retrieval evaluation uses weak-supervision (keyword-based) relevance labels**, not human-annotated judgments — a tradeoff I've stated up front, not hidden.

---

## Dataset

[Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) (Kaggle), ~23K real customer reviews with ratings, review text, and product category metadata.
