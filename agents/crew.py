"""CrewAI multi-agent crew for grid operations analysis.

Three specialised agents run sequentially:
  1. Grid Analyst   — pulls the current state of a region from the gold table.
  2. Forecaster     — projects next-week peak load and flags anomalies.
  3. Ops Reporter   — writes an executive summary for non-technical stakeholders.

The heavy ``crewai`` import is lazy (inside ``build_crew`` / ``run_crew``) so the
rest of the app and the test suite import without crewai installed. The tools wrap
the pure functions in ``agents.tools``, which are tested independently.
"""
from __future__ import annotations

from .tools import (
    detect_anomalies,
    load_gold,
    region_summary,
    seasonal_naive_forecast,
)


def _make_tools():
    """Wrap the analytics functions as CrewAI tools."""
    from crewai.tools import tool

    @tool("Region Snapshot")
    def region_snapshot(region: str) -> str:
        """Return current load/price/anomaly stats for a grid region."""
        df = load_gold()
        return str(region_summary(df, region))

    @tool("Peak Load Forecast")
    def peak_forecast(region: str) -> str:
        """Forecast next-7-day peak load for a region and flag historical anomalies."""
        df = load_gold()
        series = df[df["region"] == region]["peak_load_mw"].tolist()
        fc = seasonal_naive_forecast(series, horizon=7)
        anomalies = detect_anomalies(series)
        return str({"forecast_next_7d": fc, "anomaly_day_indices": anomalies})

    return [region_snapshot, peak_forecast]


def build_crew():
    from crewai import Agent, Crew, Process, Task

    from .llm_config import get_llm

    llm = get_llm()
    tools = _make_tools()

    analyst = Agent(
        role="Grid Analyst",
        goal="Report the current operational state of the requested grid region.",
        backstory="An energy analyst who reads live grid metrics precisely.",
        tools=tools,
        llm=llm,
        verbose=False,
    )
    forecaster = Agent(
        role="Load Forecaster",
        goal="Forecast next-week peak load and surface anomalies.",
        backstory="A quantitative forecaster focused on reliability risk.",
        tools=tools,
        llm=llm,
        verbose=False,
    )
    reporter = Agent(
        role="Ops Reporter",
        goal="Summarise findings for non-technical leadership in plain language.",
        backstory="A communicator who turns numbers into clear decisions.",
        llm=llm,
        verbose=False,
    )

    analyze = Task(
        description="Get the current snapshot for region '{region}'.",
        expected_output="A short factual summary of the region's latest metrics.",
        agent=analyst,
    )
    forecast = Task(
        description="Forecast next-week peak load for '{region}' and note any anomalies.",
        expected_output="The 7-day forecast and any anomaly flags, briefly explained.",
        agent=forecaster,
    )
    report = Task(
        description="Write a 3-4 sentence executive brief combining the analysis "
                    "and forecast for '{region}', with one recommended action.",
        expected_output="An executive-ready paragraph.",
        agent=reporter,
    )

    return Crew(
        agents=[analyst, forecaster, reporter],
        tasks=[analyze, forecast, report],
        process=Process.sequential,
        verbose=False,
    )


def run_crew(region: str) -> str:
    """Kick off the crew for a region and return the final report text."""
    crew = build_crew()
    result = crew.kickoff(inputs={"region": region})
    return str(result)
