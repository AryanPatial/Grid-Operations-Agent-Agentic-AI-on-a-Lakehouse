"""FastAPI service exposing the agentic grid analysis.

The crew runner is injected via a dependency so tests can override it with a fake —
the API contract is verified without an LLM key or the crewai package.
"""
from __future__ import annotations

from typing import Callable

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from .config import settings

app = FastAPI(title="grid-ops-agent", version="1.0.0")


class AskRequest(BaseModel):
    region: str = Field(..., min_length=1)


class AskResponse(BaseModel):
    region: str
    report: str
    llm_provider: str


def get_crew_runner() -> Callable[[str], str]:
    # Imported here so the crewai dependency is only needed at runtime.
    from agents.crew import run_crew

    return run_crew


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": settings.llm_provider}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, runner: Callable[[str], str] = Depends(get_crew_runner)) -> AskResponse:
    report = runner(req.region)
    return AskResponse(region=req.region, report=report, llm_provider=settings.llm_provider)
