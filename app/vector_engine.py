import os
import pickle
import re

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import (
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    DENSE_TOP_K,
    BM25_TOP_K,
    RRF_K,
    RERANK_POOL_K,
    FINAL_TOP_K,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text):
    """Lowercase, punctuation-stripped tokenizer used for the BM25 lexical index."""
    return _TOKEN_RE.findall(str(text).lower())


def reciprocal_rank_fusion(dense_rank, bm25_rank, k=RRF_K):
    """
    Combines two ranked result lists (as {doc_id: rank} dicts, 0 = best) into a single
    fused ranking using Reciprocal Rank Fusion. RRF is used instead of a raw score blend
    because BM25 scores and cosine-similarity scores live on incomparable scales -
    fusing by rank position sidesteps that normalization problem entirely.
    Returns a list of (doc_id, fused_score) sorted best-first.
    """
    all_ids = set(dense_rank) | set(bm25_rank)
    fused = []
    for doc_id in all_ids:
        score = 0.0
        if doc_id in dense_rank:
            score += 1.0 / (k + dense_rank[doc_id])
        if doc_id in bm25_rank:
            score += 1.0 / (k + bm25_rank[doc_id])
        fused.append((doc_id, score))
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


class VectorEngine:
    def __init__(self, db_path=CHROMA_DB_PATH, load_reranker=True):
        # 1. DATABASE CREATION:
        self.client = chromadb.PersistentClient(path=db_path)

        # 2. EMBEDDING MODEL (dense leg of retrieval):
        self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )

        # 3. COLLECTION CREATION:
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            embedding_function=self.emb_fn
        )

        # 4. BM25 LEXICAL INDEX (sparse leg of retrieval):
        # Chroma has no native full-text/BM25 search, so a BM25 index is maintained
        # alongside it, persisted next to the Chroma DB, and rebuilt on every upsert
        # (BM25's IDF statistics are corpus-wide, so it can't be updated incrementally
        # the way a vector index can).
        self._bm25_path = os.path.join(db_path, "bm25_index.pkl")
        self.bm25 = None
        self.bm25_ids = []
        self._load_bm25()

        # 5. CROSS-ENCODER RERANKER:
        # Scores (query, candidate) pairs jointly instead of independently embedding
        # them, which is slower but more precise - used only on the small fused
        # candidate pool, not the whole corpus.
        self.reranker = CrossEncoder(RERANKER_MODEL) if load_reranker else None

    # ---------------------------------------------------------------- BM25 index

    def _load_bm25(self):
        if os.path.exists(self._bm25_path):
            with open(self._bm25_path, "rb") as f:
                data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.bm25_ids = data["ids"]

    def _rebuild_bm25_from_collection(self):
        all_data = self.collection.get()
        ids = all_data["ids"]
        documents = all_data["documents"]
        tokenized_corpus = [_tokenize(doc) for doc in documents]

        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self.bm25_ids = ids

        os.makedirs(os.path.dirname(self._bm25_path), exist_ok=True)
        with open(self._bm25_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "ids": self.bm25_ids}, f)

    # ---------------------------------------------------------------- indexing

    def upsert_reviews(self, df):
        """ Insert or update the analyzed data into the Vector DB (dense + lexical indexes). """
        print(f"{len(df)} number of reviews will be upserted to the vector database.")

        ids = [str(i) for i in df.index]
        documents = df['full_text'].tolist()
        metadatas = [{
            "rating": int(row['Rating']),
            "sentiment": row['sentiment_label'],
            "consistency": float(row['consistency_score']),
            "is_shouting": bool(row['is_shouting']),
            "is_intense": bool(row['is_intense']),
            "department": str(row['Department Name']),
            # Kept even though no UI filters on these yet - enables future SKU-level
            # rollups ("which product has the most anomalies") without a re-index.
            "clothing_id": int(row['Clothing ID']),
            "class_name": str(row['Class Name']),
        } for _, row in df.iterrows()]

        # Chroma rejects a single upsert call above its internal max batch size (varies by
        # version/backend), so large corpora must be chunked - a single-call upsert works fine
        # for the small synthetic eval set but silently breaks on the full ~22K-review corpus.
        try:
            batch_size = self.client.get_max_batch_size()
        except AttributeError:
            batch_size = 4000
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        # BM25 rebuilt from the full collection (not just this batch) so its term
        # statistics stay accurate after repeated upserts.
        self._rebuild_bm25_from_collection()
        print("Vector database and BM25 index updated successfully!")

    # ---------------------------------------------------------------- retrieval legs

    @staticmethod
    def _build_where(filters):
        if not filters:
            return None
        if len(filters) > 1:
            return {"$and": [{k: v} for k, v in filters.items()]}
        return filters

    def _dense_search(self, query, n_results, where_clause):
        results = self.collection.query(query_texts=[query], n_results=n_results, where=where_clause)
        ids = results['ids'][0]
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        return ids, docs, metas

    def _bm25_search(self, query, n_results, allowed_ids=None):
        if self.bm25 is None or not self.bm25_ids:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.bm25_ids, scores), key=lambda x: x[1], reverse=True)
        if allowed_ids is not None:
            ranked = [(doc_id, s) for doc_id, s in ranked if doc_id in allowed_ids]
        return ranked[:n_results]

    # ---------------------------------------------------------------- public search API

    def search_reviews(self, query, n_results=5, filters=None):
        """
        Baseline dense-only search (semantic embedding similarity + metadata filtering).
        Kept as the "before" side of the retrieval-quality comparison in
        evaluate_retrieval.py - use hybrid_search() for production queries.
        """
        where_clause = self._build_where(filters)
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause
        )
        return results

    def hybrid_search(self, query, n_results=FINAL_TOP_K, filters=None, use_reranker=True):
        """
        True hybrid retrieval: fuses dense (embedding) search and BM25 lexical search
        with Reciprocal Rank Fusion, then reranks the fused candidate pool with a
        cross-encoder for a final precision boost. Metadata filters (rating, sentiment,
        department, etc.) are enforced on the dense leg via Chroma's native `where`
        clause; since BM25 has no metadata filtering of its own, its candidates are
        restricted to the full set of ids matching the filter (fetched separately from
        Chroma's metadata index, not just the dense leg's top-N) so the BM25 leg still
        searches the whole filtered corpus independently, instead of only re-ranking
        whatever the dense leg happened to return.
        """
        where_clause = self._build_where(filters)

        dense_ids, dense_docs, dense_metas = self._dense_search(query, DENSE_TOP_K, where_clause)
        dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense_ids)}
        doc_lookup = {doc_id: (doc, meta) for doc_id, doc, meta in zip(dense_ids, dense_docs, dense_metas)}

        allowed_ids = None
        if filters:
            filtered_ids = self.collection.get(where=where_clause, include=[])["ids"]
            allowed_ids = set(filtered_ids)
        bm25_hits = self._bm25_search(query, BM25_TOP_K, allowed_ids=allowed_ids)
        bm25_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_hits)}

        fused = reciprocal_rank_fusion(dense_rank, bm25_rank)
        candidates = fused[:max(RERANK_POOL_K, n_results)]

        # Candidates that came only from the BM25 leg won't have text/metadata yet.
        missing_ids = [doc_id for doc_id, _ in candidates if doc_id not in doc_lookup]
        if missing_ids:
            fetched = self.collection.get(ids=missing_ids)
            for doc_id, doc, meta in zip(fetched['ids'], fetched['documents'], fetched['metadatas']):
                doc_lookup[doc_id] = (doc, meta)

        ranked = [(doc_id, *doc_lookup[doc_id]) for doc_id, _ in candidates if doc_id in doc_lookup]

        if use_reranker and self.reranker is not None and ranked:
            pairs = [[query, doc] for _, doc, _ in ranked]
            scores = self.reranker.predict(pairs)
            ranked = [item for _, item in sorted(zip(scores, ranked), key=lambda x: x[0], reverse=True)]

        top = ranked[:n_results]
        return {
            "ids": [[item[0] for item in top]],
            "documents": [[item[1] for item in top]],
            "metadatas": [[item[2] for item in top]],
        }


if __name__ == "__main__":
    v_engine = VectorEngine()

    if os.path.exists('data/analyzed_reviews.csv'):
        df = pd.read_csv('data/analyzed_reviews.csv')
        v_engine.upsert_reviews(df)

        # Sample hybrid search: "sizing and fit issues"
        search_res = v_engine.hybrid_search("sizing and fit issues")
        print("\n--- HYBRID SEARCH RESULTS ---")
        for i, doc in enumerate(search_res['documents'][0]):
            meta = search_res['metadatas'][0][i]
            print(f"-> Rating: {meta['rating']} | Sentiment: {meta['sentiment']} | Review: {doc[:300]}...")

    else:
        print("Error: 'data/analyzed_reviews.csv' not found! nlp_run_pipeline.py should be run first.")
