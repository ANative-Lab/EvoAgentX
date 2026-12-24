from evoagentx.rag.schema import Corpus, TextChunk


def test_filter_by_similarity_includes_zero_at_threshold():
    zero = TextChunk(text="zero", metadata={"similarity_score": 0.0})
    positive = TextChunk(text="positive", metadata={"similarity_score": 0.5})
    missing = TextChunk(text="unscored")
    corpus = Corpus([zero, missing, positive])

    assert corpus.filter_by_similarity(0.0) == [zero, positive]
    assert corpus.filter_by_similarity(0.5) == [positive]
