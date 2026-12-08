"""FastAPI server for the Cook County Van Planner PRD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agent import AGENT_MODEL_MAP, build_adk_root_agent
from .bq_client import USE_LIVE_BQ
from .tools import (
    apply_field_input,
    generate_three_approved_outputs,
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


class AdkRunRequest(BaseModel):
    prompt: str = "Propose two ranked plans for January 2027 in Cook County."


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "county": "Cook, IL (17031)",
        "live_bigquery": USE_LIVE_BQ,
        "agent_models": AGENT_MODEL_MAP,
    }


@app.post("/api/propose")
def propose(req: ProposeRequest):
    return propose_two_ranked_plans(
        month_label=req.month_label,
        approved_field_notes=req.approved_field_notes,
    )


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    return apply_field_input(req.text)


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


@app.post("/api/adk-run")
async def run_live_adk(req: AdkRunRequest):
    """Execute the real Google ADK multi-agent pipeline and return per-agent events + session.state."""
    try:
        from google.adk.runners import InMemoryRunner
        from google.genai import types

        adk_agent = build_adk_root_agent()
        runner = InMemoryRunner(agent=adk_agent, app_name="van_planner_adk")
        session = await runner.session_service.create_session(
            app_name="van_planner_adk",
            user_id="maria_outreach",
        )

        content = types.Content(role="user", parts=[types.Part(text=req.prompt)])
        events_out: list[dict[str, Any]] = []
        observed_state_keys: list[str] = []

        async for event in runner.run_async(
            user_id="maria_outreach",
            session_id=session.id,
            new_message=content,
        ):
            parts_text = []
            tool_calls = []
            state_written = []
            if event.actions and event.actions.state_delta:
                for k in event.actions.state_delta.keys():
                    state_written.append(k)
                    if k not in observed_state_keys:
                        observed_state_keys.append(k)

            if event.content and event.content.parts:
                for p in event.content.parts:
                    if getattr(p, "text", None):
                        parts_text.append(p.text)
                    if getattr(p, "function_call", None):
                        tool_calls.append(p.function_call.name)
                    if getattr(p, "function_response", None):
                        resp_obj = getattr(p.function_response, "response", None)
                        if isinstance(resp_obj, dict) and "error" in resp_obj:
                            parts_text.append(f"[Tool Error: {resp_obj['error']}]")

            # Skip pure user-echo wrapper events emitted by @node transitions unless they wrote state
            if event.author == "plan_graph" and not state_written:
                continue

            if parts_text or tool_calls or state_written:
                events_out.append({
                    "author": event.author,
                    "model": AGENT_MODEL_MAP.get(event.author, "deterministic_workflow_node"),
                    "tools": tool_calls,
                    "state_written": state_written,
                    "text": "\n".join(parts_text),
                })

        updated_session = await runner.session_service.get_session(
            app_name="van_planner_adk",
            user_id="maria_outreach",
            session_id=session.id,
        )
        if updated_session and updated_session.state:
            for k in updated_session.state.keys():
                if k not in observed_state_keys:
                    observed_state_keys.append(k)

        return {
            "status": "ok",
            "agent_models": AGENT_MODEL_MAP,
            "events": events_out,
            "session_state_keys": observed_state_keys,
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_INDEX)
