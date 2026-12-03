"""FastAPI backend.

The client sends its own LLM key in the ``X-LLM-API-Key`` header on every call
that may invoke a model. The key lives only for the duration of that request.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import __version__
from .forecast import list_scenarios, load_dataset
from .graph import Ctx, build_graph
from .llm import DEFAULT_MODELS, PROVIDERS, LLMChoice, MissingAPIKey, make_llm

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
DB_PATH = os.getenv("CHECKPOINT_DB", str(Path(__file__).resolve().parent.parent / "checkpoints.sqlite"))

app = FastAPI(title="Runway Sentinel", version=__version__,
              description="LangGraph multi-agent 13-week cash-runway early-warning API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-LLM-API-Key"],
)

_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
graph = build_graph(SqliteSaver(_conn))


class LLMOptions(BaseModel):
    provider: Literal[PROVIDERS] = Field(default=os.getenv("LLM_PROVIDER", "gemini"))  # type: ignore[valid-type]
    model: str | None = None


class RunRequest(LLMOptions):
    scenario: str = "late_whale"
    question: str = "What is our 13-week cash outlook and what should we do about it?"


class ApprovalRequest(LLMOptions):
    decision: Literal["approve", "revise", "reject"]
    approver: str = "CEO"
    note: str = ""
    exclude: list[str] = []


def _ctx(opts: LLMOptions, api_key: str | None) -> Ctx:
    try:
        return Ctx(llm=make_llm(LLMChoice(opts.provider, opts.model), api_key))
    except MissingAPIKey as e:
        raise HTTPException(400, str(e)) from None


def _view(thread_id: str) -> dict:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snap.values:
        raise HTTPException(404, "unknown run")
    v = dict(snap.values)
    pending = [i.value for t in snap.tasks for i in t.interrupts]
    return {"run_id": thread_id, "pending_approval": pending[0] if pending else None, **v}


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "version": __version__}


@app.get("/api/config")
def config() -> dict:
    return {"providers": list(PROVIDERS), "default_provider": os.getenv("LLM_PROVIDER", "gemini"),
            "default_models": DEFAULT_MODELS}


@app.get("/api/scenarios")
def scenarios() -> list[dict]:
    out = []
    for s in list_scenarios():
        co = load_dataset(s).company
        out.append({"id": s, "company": co.name, "opening_balance": co.opening_balance, "min_cash": co.min_cash})
    return out


@app.post("/api/runs")
def start_run(req: RunRequest, x_llm_api_key: str | None = Header(default=None)) -> dict:
    if req.scenario not in list_scenarios():
        raise HTTPException(404, f"unknown scenario {req.scenario!r}")
    ctx = _ctx(req, x_llm_api_key)
    run_id = uuid.uuid4().hex[:12]
    graph.invoke({"scenario": req.scenario, "question": req.question[:500],
                  "llm": {"provider": req.provider, "model": LLMChoice(req.provider, req.model).model_id}},
                 {"configurable": {"thread_id": run_id}}, context=ctx)
    return _view(run_id)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return _view(run_id)


@app.post("/api/runs/{run_id}/approval")
def approve(run_id: str, req: ApprovalRequest, x_llm_api_key: str | None = Header(default=None)) -> dict:
    view = _view(run_id)
    if not view["pending_approval"]:
        raise HTTPException(409, "run is not waiting for approval")
    ctx = _ctx(req, x_llm_api_key)
    graph.invoke(Command(resume=req.model_dump(include={"decision", "approver", "note", "exclude"})),
                 {"configurable": {"thread_id": run_id}}, context=ctx)
    return _view(run_id)


if WEB_DIR.is_dir():  # same frontend that GitHub Pages hosts; API routes above take precedence
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
