"""OPTIONAL: Semantic Kernel variant of the orchestration layer.

This is an *alternative* to the CrewAI crew in ``crew.py`` — not run alongside it.
It shows the same grid-analysis flow implemented with Microsoft Semantic Kernel,
which fits an Azure OpenAI shop. Swap it in by pointing the API's ``run`` call here.

Requires: ``pip install semantic-kernel`` and Azure/OpenAI credentials.
"""
from __future__ import annotations

from .tools import load_gold, region_summary, seasonal_naive_forecast


def build_kernel():
    """Construct a Semantic Kernel with the grid tools registered as functions."""
    import semantic_kernel as sk
    from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
    from semantic_kernel.functions import kernel_function

    kernel = sk.Kernel()
    kernel.add_service(OpenAIChatCompletion(service_id="chat"))

    class GridPlugin:
        @kernel_function(description="Current metrics for a grid region")
        def snapshot(self, region: str) -> str:
            return str(region_summary(load_gold(), region))

        @kernel_function(description="7-day peak-load forecast for a region")
        def forecast(self, region: str) -> str:
            df = load_gold()
            series = df[df["region"] == region]["peak_load_mw"].tolist()
            return str(seasonal_naive_forecast(series, horizon=7))

    kernel.add_plugin(GridPlugin(), plugin_name="grid")
    return kernel


async def run_kernel(region: str) -> str:
    """Invoke the grid plugin functions and return a combined summary."""
    kernel = build_kernel()
    snap = await kernel.invoke(plugin_name="grid", function_name="snapshot", region=region)
    fc = await kernel.invoke(plugin_name="grid", function_name="forecast", region=region)
    return f"Snapshot: {snap}\nForecast: {fc}"
