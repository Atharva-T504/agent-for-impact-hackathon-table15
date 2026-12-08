"""FastAPI server for the Cook County Van Planner PRD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .tools import (
    generate_three_approved_outputs,
    parse_field_note_for_consent,
    propose_two_ranked_plans,
)

app = FastAPI(title="Van Planner · Cook County Mobile Screening Agent (Table 15)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class ProposeRequest(BaseModel):
    month_label: str = "January 2027"
    approved_field_notes: list[dict[str, Any]] = []


class AnalyzeRequest(BaseModel):
    text: str


class ApproveRequest(BaseModel):
    month_label: str = "January 2027"
    plan_id: str = "plan_a"
    approved_field_notes: list[dict[str, Any]] = []


@app.get("/api/health")
def health():
    return {"status": "ok", "county": "Cook, IL (17031)"}


@app.post("/api/propose")
def propose(req: ProposeRequest):
    return propose_two_ranked_plans(
        month_label=req.month_label,
        approved_field_notes=req.approved_field_notes,
    )


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    return parse_field_note_for_consent(req.text)


@app.post("/api/approve")
def approve(req: ApproveRequest):
    proposal = propose_two_ranked_plans(
        month_label=req.month_label,
        approved_field_notes=req.approved_field_notes,
    )
    selected_plan = proposal["plans"].get(req.plan_id, proposal["plans"]["plan_a"])
    outputs = generate_three_approved_outputs(
        selected_plan=selected_plan,
        month_label=req.month_label,
        approved_field_notes=req.approved_field_notes,
    )
    return {
        "approved_plan": selected_plan,
        "outputs": outputs,
    }


@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_INDEX)
