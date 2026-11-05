"""Offline evaluation gates. Live judge scores stay null without provider keys."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

DATASET = Path("evaluation/dataset/rag_eval_dataset.json")
FIXTURE = DATASET.parent / "aurora_report.pdf"

# Bands from the committed offline run (docs/BENCHMARKS.md and evaluation/reports).
BANDS = {
    "dense": {"recall@5": 0.9375, "mrr": 0.7047, "ndcg@5": 0.7561},
    "keyword": {"recall@5": 0.9375, "mrr": 0.9479, "ndcg@5": 0.9375},
    "hybrid": {"recall@5": 0.9375, "mrr": 0.8214, "ndcg@5": 0.8433},
}


def _ensure_fixture() -> None:
    if FIXTURE.exists():
        return
    spec = importlib.util.spec_from_file_location("generate_eval_fixture", Path("scripts/generate_eval_fixture.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_fixture_pdf(FIXTURE)


@pytest.fixture(scope="module", autouse=True)
def _fixture_pdf():
    _ensure_fixture()


async def test_offline_retrieval_stays_inside_recorded_bands(tmp_path):
    from evaluation.runners.retrieval_eval import run

    report = await run(DATASET, tmp_path / "retrieval.json")
    assert report["questions"] == 16
    for strategy, expected in BANDS.items():
        actual = report["strategies"][strategy]
        for metric, value in expected.items():
            assert abs(actual[metric] - value) <= 0.02, (strategy, metric, actual[metric], value)


async def test_generation_reports_citation_precision_and_null_judge_scores(tmp_path):
    from evaluation.runners.generation_eval import run

    report = await run(DATASET, tmp_path / "generation.json")
    assert isinstance(report["citation_precision"], float)
    assert 0.0 <= report["citation_precision"] <= 1.0
    assert report["faithfulness"] is None
    assert report["answer_relevance"] is None
    assert "faithfulness" in report["requires_credentials_for"]


async def test_chunking_benchmark_emits_five_configurations(tmp_path):
    from evaluation.runners.chunking_benchmark import run

    report = await run(DATASET, tmp_path / "chunking.json")
    assert set(report["configurations"]) == {
        "fixed-256",
        "fixed-512",
        "fixed-1024",
        "recursive-512",
        "recursive-1024",
    }
    for name, row in report["configurations"].items():
        assert row["recall@5"] >= 0.0, name
        assert (tmp_path / "chunking.json").is_file()
