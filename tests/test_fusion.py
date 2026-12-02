from app.fusion import reciprocal_rank_fusion


def test_document_in_both_rankings_wins():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert ids[:2] == [1, 3]  # 1: ranks 1+3, 3: ranks 3+1 -> tie, broken by id
    assert set(ids) == {1, 2, 3, 4}


def test_scores_follow_formula():
    fused = dict(reciprocal_rank_fusion([[10], [10]], k=60))
    assert abs(fused[10] - 2 / 61) < 1e-12


def test_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []


def test_single_ranking_preserves_order():
    fused = reciprocal_rank_fusion([[5, 6, 7]])
    assert [d for d, _ in fused] == [5, 6, 7]
