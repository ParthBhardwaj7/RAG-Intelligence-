"""Locust workload shape stays importable without starting a run or patching the process."""

from __future__ import annotations

import ast
from pathlib import Path


def test_locust_workloads_cover_query_ingest_studio_and_rate_limits():
    tree = ast.parse(Path("load_tests/locustfile.py").read_text(encoding="utf-8"))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    assert {"QueryUser", "IngestionUser", "StudioUser", "RateLimitUser"} <= set(classes)

    def methods(name: str) -> set[str]:
        return {node.name for node in classes[name].body if isinstance(node, ast.FunctionDef)}

    assert {"ask_question", "list_documents"} <= methods("QueryUser")
    assert "ingest_cycle" in methods("IngestionUser")
    assert {"summary", "activity", "usage", "settings", "inspect"} <= methods("StudioUser")
    assert "burst_queries" in methods("RateLimitUser")

    assigns = {
        node.targets[0].id: node.value
        for node in classes["RateLimitUser"].body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert isinstance(assigns["fixed_count"], ast.Constant)
    assert assigns["fixed_count"].value == 2
