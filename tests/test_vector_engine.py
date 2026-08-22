from vector_engine import VectorEngine, _tokenize, reciprocal_rank_fusion


def test_tokenize_lowercases_and_strips_punctuation():
    assert _tokenize("Runs SMALL!! Very tight.") == ["runs", "small", "very", "tight"]


def test_rrf_favors_docs_ranked_high_in_both_lists():
    dense_rank = {"a": 0, "b": 1, "c": 2}
    bm25_rank = {"b": 0, "a": 1, "c": 2}
    fused_ids = [doc_id for doc_id, _ in reciprocal_rank_fusion(dense_rank, bm25_rank, k=60)]
    # "a" and "b" sit near the top of both lists, "c" sits at the bottom of both.
    assert set(fused_ids[:2]) == {"a", "b"}
    assert fused_ids[-1] == "c"


def test_rrf_includes_docs_present_in_only_one_list():
    dense_rank = {"a": 0}
    bm25_rank = {"b": 0}
    fused_ids = {doc_id for doc_id, _ in reciprocal_rank_fusion(dense_rank, bm25_rank, k=60)}
    assert fused_ids == {"a", "b"}


def test_rrf_scores_are_higher_for_better_ranks():
    dense_rank = {"a": 0, "b": 5}
    fused = dict(reciprocal_rank_fusion(dense_rank, {}, k=60))
    assert fused["a"] > fused["b"]


def test_build_where_single_filter_passthrough():
    assert VectorEngine._build_where({"rating": 5}) == {"rating": 5}


def test_build_where_multiple_filters_uses_and():
    where = VectorEngine._build_where({"rating": 5, "sentiment": "positive"})
    assert where == {"$and": [{"rating": 5}, {"sentiment": "positive"}]}


def test_build_where_no_filters_returns_none():
    assert VectorEngine._build_where(None) is None
    assert VectorEngine._build_where({}) is None
