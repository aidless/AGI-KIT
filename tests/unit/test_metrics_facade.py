"""Regression: collectors must be reachable through the ``metrics`` façade.

``agents/base.py``, ``rag/store.py`` and ``llms/ollama.py`` read counters as
``metrics.<name>``.  Before the façade resolved module globals, every
``Agent.run()`` raised ``AttributeError`` (the counter lookup happened inside
the step loop and again in the ``except``/``finally`` handlers), so the shipped
agent runtime could never return an answer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agi_kit.agents.react import ReActAgent
from agi_kit.llms.base import LLM, LLMResponse
from agi_kit.observability import metrics
from agi_kit.observability.metrics import agent_runs_total, rag_search_total
from agi_kit.tools.base import ToolRegistry


class _FinalLLM(LLM):
    """Stub backend that always answers with a valid ``final`` JSON block."""

    def __init__(self) -> None:
        super().__init__("stub")

    def chat(self, messages, *, max_tokens=512, temperature=0.0, stop=None, **kwargs):  # noqa: ANN001
        return LLMResponse(content='```json\n{"final": "42"}\n```', model="stub")


def test_facade_exposes_module_level_collectors():
    assert metrics.agent_runs_total is agent_runs_total
    assert metrics.rag_search_total is rag_search_total
    with pytest.raises(AttributeError):
        metrics.this_collector_does_not_exist
    with pytest.raises(AttributeError):
        metrics.__deepcopy__  # dunder lookups must not be answered


def test_agent_run_returns_final_answer_instead_of_raising():
    agent = ReActAgent(_FinalLLM(), tools=ToolRegistry(), max_steps=3)
    assert agent.run("what is 6*7?") == "42"
