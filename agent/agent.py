"""8-Agent Google ADK Architecture for Cook County Van Planner (Team Build Plan).

Agents (all 8):
1. Coordinator (Root LlmAgent)  -> invokes Workflow tool `plan_graph` (timeout=120.0)
2. Burden Agent                 -> writes state.burden (distinct output_key)
3. Access Agent                 -> writes state.access (distinct output_key)
4. Trend Agent                  -> writes state.trend (distinct output_key)
5. Planner                      -> writes state.plan (race-free; revises on rejection)
6. Equity Auditor               -> include_contents='none' (isolated ACS audit, writes state.audit)
7. Scale Checker                -> conflicting prompt (hedge, cite, refuse; writes state.scale_check)
8. Communicator                 -> opposite prompt (warm, 6th-grade EN/ES; writes state.outputs)
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from .tools import (
    apply_field_input,
    equity_audit,
    gather_supply_evidence,
    gather_tract_evidence,
    generate_three_approved_outputs,
    propose_two_ranked_plans,
    trend_summary,
)

MODEL_NAME = os.getenv("ADK_MODEL", "gemini-2.5-flash")
MCP_TOOLBOX_URL = os.getenv("MCP_TOOLBOX_URL", "")


class PlanRequest(BaseModel):
    month_label: str = "January 2027"


def _optional_mcp_tools() -> list[Any]:
    """Attach MCP Toolbox for Databases tools when MCP_TOOLBOX_URL is configured."""
    if not MCP_TOOLBOX_URL:
        return []
    try:
        from google.adk.tools.mcp_tool import McpToolset
        from google.adk.tools.mcp_tool.mcp_session_manager import SseConnectionParams

        return [McpToolset(connection_params=SseConnectionParams(url=f"{MCP_TOOLBOX_URL}/mcp/sse"))]
    except Exception:
        return []


def build_adk_root_agent():
    """Construct the 8-agent ADK system with Workflow wrapped as a tool on Coordinator."""
    from google.adk import Event, Workflow
    from google.adk.agents import Context, LlmAgent
    from google.adk.workflow import START, node

    mcp_tools = _optional_mcp_tools()

    # 3 Parallel Evidence Gatherers (distinct output_keys)
    burden_agent = LlmAgent(
        name="burden_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_tract_evidence` for Cook County (17031). Return race-free tract burden, "
            "no-vehicle, lack-of-transport, and checkup rates. Never request demographic/race data."
        ),
        tools=[gather_tract_evidence, *mcp_tools],
        output_key="burden",
    )

    access_agent = LlmAgent(
        name="access_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_supply_evidence` for Cook County (17031). Include care_sites_state and "
            "live shortage_areas (never UNION with shortage_facilities)."
        ),
        tools=[gather_supply_evidence, *mcp_tools],
        output_key="access",
    )

    trend_agent = LlmAgent(
        name="trend_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `trend_summary` for Cook County (17031) on 201-week HSA respiratory data. "
            "Label all outputs Regional HSA."
        ),
        tools=[trend_summary, *mcp_tools],
        output_key="trend",
    )

    # Planner (NO race inputs; uses optional {field_inputs?})
    planner_agent = LlmAgent(
        name="planner_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Van Planner. Using {burden}, {access}, {trend}, and optional {field_inputs?}, "
            "call `propose_two_ranked_plans` to produce Plan A (Severity-First) and Plan B (Reach-Weighted). "
            "If {audit?} or {scale_check?} flags a rejection, revise the plan. Never use race as an input."
        ),
        tools=[propose_two_ranked_plans],
        output_key="plan",
    )

    # Equity Auditor (STRICT CONTEXT ISOLATION: include_contents='none')
    equity_auditor = LlmAgent(
        name="equity_auditor",
        model=MODEL_NAME,
        include_contents="none",
        instruction=(
            "You are the context-isolated Equity Auditor. You see ONLY {plan} and ACS demographics—"
            "never the Planner's reasoning. Call `equity_audit` and flag any group with representation "
            "ratio < 0.80 against Cook County's baseline."
        ),
        tools=[equity_audit, *mcp_tools],
        output_key="audit",
    )

    # Scale Checker (Conflicting prompt: hedge, cite, refuse)
    scale_checker = LlmAgent(
        name="scale_checker",
        model=MODEL_NAME,
        instruction=(
            "You are the strict Scale Checker. Always hedge, cite exact spatial scales, and refuse any "
            "claim finer than its source resolution (e.g., never cite 5-county HSA flu or 12 km PM2.5 "
            "as neighborhood-level facts). Review {plan} and {trend} and report `needs_escalation` if violated."
        ),
        output_key="scale_check",
    )

    # Communicator (Opposite prompt: warm, plain, 6th-grade EN/ES)
    communicator_agent = LlmAgent(
        name="communicator_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Community Communicator. Your tone is the opposite of the Scale Checker: "
            "warm, plain, 6th-grade reading level in English and Spanish, zero statistical jargon. "
            "Using {plan}, {audit}, and {scale_check}, call `generate_three_approved_outputs`."
        ),
        tools=[generate_three_approved_outputs],
        output_key="outputs",
    )

    @node
    async def run_deterministic_plan_node(ctx: Context):
        """Deterministic Workflow node computing Plan A/B + Equity Audit + Trend Escalation."""
        req_month = ctx.state.get("month_label", "January 2027")
        field_inputs = ctx.state.get("field_inputs", [])
        proposal = propose_two_ranked_plans(month_label=req_month, approved_field_notes=field_inputs)
        ctx.state["plan"] = proposal
        ctx.state["audit"] = proposal["plans"]["plan_a"]["audit"]
        ctx.state["trend"] = proposal["regional_context"]
        escalations = proposal["plans"]["plan_a"]["audit"]["escalations"]
        ctx.state["needs_escalation"] = bool(escalations)
        ctx.state["escalation_reason"] = escalations[0]["message"] if escalations else ""
        return Event(
            message=(
                f"Computed Plan A & B for {req_month}. "
                f"Escalations: {len(escalations)} ({ctx.state['escalation_reason']})"
            )
        )

    @node
    async def finalize_workflow_node(ctx: Context):
        """Single terminal node converging Equity Auditor and Scale Checker."""
        return Event(
            message=(
                f"Workflow complete. Audit + Scale checks finished. "
                f"needs_escalation={ctx.state.get('needs_escalation', False)}"
            )
        )

    plan_graph = Workflow(
        name="plan_graph",
        description="Runs parallel evidence gathering, deterministic scoring, equity audit, and scale checks for Cook County.",
        input_schema=PlanRequest,
        timeout=120.0,
        edges=[
            (START, burden_agent),
            (START, access_agent),
            (START, trend_agent),
            (burden_agent, run_deterministic_plan_node),
            (access_agent, run_deterministic_plan_node),
            (trend_agent, run_deterministic_plan_node),
            (run_deterministic_plan_node, equity_auditor),
            (run_deterministic_plan_node, scale_checker),
            (equity_auditor, finalize_workflow_node),
            (scale_checker, finalize_workflow_node),
        ],
    )

    # Root Coordinator LlmAgent wrapping Workflow as a tool (cannot be in sub_agents)
    return LlmAgent(
        name="coordinator_root",
        model=MODEL_NAME,
        instruction=(
            "You are the Coordinator for Maria (Cook County outreach lead). "
            "Invoke `plan_graph` with a JSON string like '{\"month_label\": \"January 2027\"}' to propose Plan A & B. "
            "If `needs_escalation` is true, pause and surface `escalation_reason` to Maria. "
            "If Maria shares field notes, call `apply_field_input` and ask 'Add this to the decision?' before changing anything. "
            "When Maria approves, delegate to `communicator_agent` to generate the 3 deliverables."
        ),
        tools=[plan_graph, apply_field_input, generate_three_approved_outputs],
        sub_agents=[planner_agent, communicator_agent],
    )


try:
    root_agent = build_adk_root_agent()
except Exception:
    root_agent = None
