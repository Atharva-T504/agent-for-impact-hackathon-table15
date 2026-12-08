"""FastAPI server exposing the 4-Agent Mobile Clinic Broker and Command Center UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agent import run_pipeline_demo
from .tools import answer_edge_case_question

app = FastAPI(title="A4I Challenge 5 — Mobile Care Broker (Table 15)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class PlanRequest(BaseModel):
    county_fips: str = "13121"
    budget_per_saturday: float = 2500.0
    capacity_per_saturday: int = 40


class AskRequest(BaseModel):
    question: str
    county_fips: str = "13121"


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "mockup_demo"}


@app.post("/api/run-plan")
def run_plan(req: PlanRequest):
    return run_pipeline_demo(
        county_fips=req.county_fips,
        budget_per_saturday=req.budget_per_saturday,
        capacity_per_saturday=req.capacity_per_saturday,
    )


@app.post("/api/ask")
def ask(req: AskRequest):
    return answer_edge_case_question(req.question, county_fips=req.county_fips)


@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_INDEX)
