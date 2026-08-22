# Central configuration for ReviewLens: data paths, model names, and retrieval
# parameters. Kept in one place so every module (pipeline, vector engine, RAG
# engine, dashboard, eval harness) stays in sync when a model or path changes.

# --- Data paths ---
RAW_DATA_PATH = "data/reviews.csv"
CLEAN_DATA_PATH = "data/clean_reviews.csv"
ANALYZED_DATA_PATH = "data/analyzed_reviews.csv"
EVAL_RESULTS_PATH = "data/retrieval_eval_results.json"

# --- Vector store ---
CHROMA_DB_PATH = "./chroma_db_v2"
CHROMA_COLLECTION_NAME = "customer_reviews"

# --- Models ---
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0

# --- Hybrid retrieval (BM25 + dense fusion + reranking) ---
DENSE_TOP_K = 20     # candidates pulled from the vector (dense) leg before fusion
BM25_TOP_K = 20       # candidates pulled from the BM25 (lexical) leg before fusion
RRF_K = 60            # Reciprocal Rank Fusion smoothing constant (standard default from the RRF paper)
RERANK_POOL_K = 15    # how many fused candidates get scored by the cross-encoder
FINAL_TOP_K = 5       # results returned to the caller after reranking
RAG_CONTEXT_TOP_K = 6  # reviews passed as LLM context in RAGEngine

# --- NLP batch pipeline sampling ---
PIPELINE_SAMPLE_SIZE = 1000
PIPELINE_NEGATIVE_OVERSAMPLE = 1000
