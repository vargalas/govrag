"""The cost meter (D2-06): adds ``usage.cost`` of every model call, counts calls without one.

The cost is what the provider reported in the reply. A call whose reply carries no cost is
counted apart and adds nothing: no figure is ever estimated or invented.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def reported_cost(usage: Any) -> float | None:
    """``usage.cost`` as a float; None when it is missing or not a finite number."""
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        value = usage.get("cost")
    else:
        extra = getattr(usage, "model_extra", None)
        value = extra.get("cost") if isinstance(extra, Mapping) else getattr(usage, "cost", None)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


class CostMeter:
    """The sum of the reported costs of a run; safe to use from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls = 0
        self._calls_without_cost = 0
        self._total_cost = 0.0

    def add(self, *, cost: float | None) -> None:
        """Count one model call; ``None`` means its reply carried no cost."""
        with self._lock:
            self._calls += 1
            if cost is None:
                self._calls_without_cost += 1
            else:
                self._total_cost += cost

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    @property
    def calls_without_cost(self) -> int:
        with self._lock:
            return self._calls_without_cost

    @property
    def total_cost(self) -> float:
        with self._lock:
            return self._total_cost


class CostCallback(BaseCallbackHandler):
    """Feeds a meter from ``llm_output["token_usage"]["cost"]`` after every chat call."""

    def __init__(self, meter: CostMeter) -> None:
        super().__init__()
        self.meter = meter

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            llm_output = response.llm_output or {}
            cost = reported_cost(llm_output.get("token_usage"))
        except Exception:  # reading the cost must never break the model call
            cost = None
        self.meter.add(cost=cost)
