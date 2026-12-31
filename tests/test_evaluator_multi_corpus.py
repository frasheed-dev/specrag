"""Tests for multi-corpus evaluator and normalized answer correctness scoring."""

from specrag.evaluator import BenchmarkRunner
from specrag.schemas import DocumentChunk


def test_evaluate_retrieval_rejects_unrelated_table_in_same_doc():
    """R1.1: Two tables in one document; retrieving only the wrong table scores a miss (0)."""
    runner = BenchmarkRunner()
    wrong_table = DocumentChunk(
        chunk_id="doc_table_2",
        doc_id="t2_ragbench_corpus.md",
        text="Table 2. Microsoft Cloud Annual Growth\n| Metric | Value |\n|---|---|\n| Revenue | 137.4 |",
        is_table=True,
        section_breadcrumbs=["Microsoft Cloud"],
        metadata={"row_count": 2},
    )

    hit, mrr, table_intact = runner.evaluate_retrieval(
        retrieved_chunks=[wrong_table],
        expected_doc_id="t2_ragbench_corpus.md",
        expected_section="Table 1. Alphabet Segment Operating Performance",
        ground_truth_answer="33,088",
    )
    assert hit is False
    assert mrr == 0.0
    assert table_intact is False


def test_evaluate_retrieval_right_table_at_rank_2_scores_half_mrr():
    """R1.2: Wrong table at rank 1 and right table at rank 2 scores reciprocal rank 0.5."""
    runner = BenchmarkRunner()
    wrong_table = DocumentChunk(
        chunk_id="doc_table_2",
        doc_id="t2_ragbench_corpus.md",
        text="Table 2. Microsoft Cloud Annual Growth\n| Metric | Value |\n|---|---|\n| Revenue | 137.4 |",
        is_table=True,
        section_breadcrumbs=["Microsoft Cloud"],
        metadata={"row_count": 2},
    )
    right_table = DocumentChunk(
        chunk_id="doc_table_1",
        doc_id="t2_ragbench_corpus.md",
        text="Table 1. Alphabet Segment Operating Performance\n| Segment | 2023 |\n|---|---|\n| Google Cloud | 33,088 |",
        is_table=True,
        section_breadcrumbs=["Alphabet Segment Operating Performance"],
        metadata={"row_count": 2},
    )

    hit, mrr, table_intact = runner.evaluate_retrieval(
        retrieved_chunks=[wrong_table, right_table],
        expected_doc_id="t2_ragbench_corpus.md",
        expected_section="Table 1. Alphabet Segment Operating Performance",
        ground_truth_answer="33,088",
    )
    assert hit is True
    assert mrr == 0.5
    assert table_intact is True


def test_evaluate_retrieval_rejects_similarly_named_doc():
    """R1.3: A similarly named document (e.g. spec_10.md or v2_spec_1.md) does not match spec_1.md."""
    runner = BenchmarkRunner()
    similar_doc_1 = DocumentChunk(
        chunk_id="c1",
        doc_id="spec_10.md",
        text="Table 1. Power Specifications\n| TDP | 400 W |",
        is_table=True,
        section_breadcrumbs=["Table 1. Power Specifications"],
        metadata={"row_count": 2},
    )
    similar_doc_2 = DocumentChunk(
        chunk_id="c2",
        doc_id="v2_spec_1.md",
        text="Table 1. Power Specifications\n| TDP | 400 W |",
        is_table=True,
        section_breadcrumbs=["Table 1. Power Specifications"],
        metadata={"row_count": 2},
    )

    hit, mrr, table_intact = runner.evaluate_retrieval(
        retrieved_chunks=[similar_doc_1, similar_doc_2],
        expected_doc_id="spec_1.md",
        expected_section="Table 1. Power Specifications",
        ground_truth_answer="400 W",
    )
    assert hit is False
    assert mrr == 0.0
    assert table_intact is False


def test_evaluate_answer_correctness():
    """Verify numeric, percentage, and currency normalization during answer evaluation."""
    runner = BenchmarkRunner()

    # Direct numerical match with comma formatting
    assert runner.evaluate_answer_correctness("1,080 MHz", "1080 MHz") == 1.0

    # Currency match
    assert runner.evaluate_answer_correctness("$42.5 million", "$42.5M") == 1.0
    assert runner.evaluate_answer_correctness("33,088", "33088") == 1.0

    # Percentage match
    assert runner.evaluate_answer_correctness("5.2%", "5.2 %") == 1.0

    # Negative / Mismatch
    assert runner.evaluate_answer_correctness("310 W", "400 W") == 0.0
    assert runner.evaluate_answer_correctness("TSMC", "Intel") == 0.0


def test_load_dataset_by_name():
    """Verify loading different public benchmark suites by name."""
    import pytest

    runner = BenchmarkRunner()

    # T2-RAGBench
    docs_t2, golden_t2 = runner.load_benchmark_data("t2")
    assert len(golden_t2) == 20
    assert len(docs_t2) >= 1

    # IBM TechReport
    docs_ibm, golden_ibm = runner.load_benchmark_data("ibm")
    assert len(golden_ibm) == 20
    assert len(docs_ibm) >= 1

    # Invalid dataset raises ValueError
    with pytest.raises(ValueError):
        runner.load_benchmark_data("invalid_corpus")
