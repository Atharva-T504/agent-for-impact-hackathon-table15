"""8-Agent Google ADK Architecture aligned with Data Lane Handoff (`data/DATA_LANE_HANDOFF.md`).

Uses Data Lane's BigQuery tables (`planner_siting_tracts`, `audit_demographics`,
`county_context_guardrails`) and FunctionTools (`data/tools.py`) when `USE_LIVE_BQ=true`,
with seamless deterministic fallback (`agent/tools.py`) for local/offline mode.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from .bq_client import USE_LIVE_BQ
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

    # Load Data Lane's BigQuery FunctionTools when USE_LIVE_BQ=true
    dl_propose = dl_audit = dl_guardrails = dl_inspect = None
    if USE_LIVE_BQ:
        try:
            from data.tools import (
                audit_clinic_schedule,
                get_county_scale_guardrails,
                inspect_tract_detail,
                propose_clinic_schedule,
            )
            dl_propose = propose_clinic_schedule
            dl_audit = audit_clinic_schedule
            dl_guardrails = get_county_scale_guardrails
            dl_inspect = inspect_tract_detail
        except Exception:
            pass

    planner_tools = [t for t in (dl_propose, propose_two_ranked_plans) if t is not None]
    auditor_tools = [t for t in (dl_audit, equity_audit, *mcp_tools) if t is not None]
    guardrail_tools = [t for t in (dl_guardrails, trend_summary, *mcp_tools) if t is not None]
    comm_tools = [t for t in (dl_inspect, generate_three_approved_outputs) if t is not None]

    # 3 Parallel Evidence Gatherers (distinct output_keys)
    burden_agent = LlmAgent(
        name="burden_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_tract_evidence` for Cook County (17031). Pull race-free tract burden from "
            "`a4i_health.v_planner_siting` (`pct_uninsured_18_64`, `pct_missed_checkup`, `pct_no_vehicle`, "
            "`pct_lack_transport`, `van_need_score`). NEVER request demographic or race columns."
        ),
        tools=[gather_tract_evidence, *mcp_tools],
        output_key="burden",
    )

    access_agent = LlmAgent(
        name="access_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_supply_evidence` for Cook County (17031). Pull `care_sites_state` (including "
            "`TOT_OPER_HR_PER_WEEK` and cross-border clinics) and live `shortage_areas` (`hpsa_score`, "
            "498 live designations in Cook County). NEVER UNION `shortage_areas` with `shortage_facilities`."
        ),
        tools=[gather_supply_evidence, *mcp_tools],
        output_key="access",
    )

    trend_agent = LlmAgent(
        name="trend_agent",
        model=MODEL_NAME,
        instruction=(
            "Call `get_county_scale_guardrails` (if available) and `trend_summary` for Cook County (17031). "
            "Report the 201-week multi-county HSA respiratory baseline and 12 km PM2.5 grid guardrail. "
            "Explicitly label all outputs as Regional HSA or 12 km grid—never tract-level."
        ),
        tools=guardrail_tools,
        output_key="trend",
    )

    # Planner (NO race inputs; supports Draft 1 -> Revise -> Draft 2)
    planner_agent = LlmAgent(
        name="planner_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Van Planner for Maria in Cook County (17031). Using {burden}, {access}, {trend}, "
            "and optional {field_inputs?}, produce a race-blind 4-Saturday schedule.\n"
            "- If `propose_clinic_schedule` is available, run Draft 1 (`min_spacing_km=0.0, use_naive_incounty_distance=True`) "
            "or revise to Draft 2 (`min_spacing_km=4.5, use_naive_incounty_distance=False`) if {audit?} returns REVISE_REQUIRED.\n"
            "- Always also provide Plan A (Severity-First) and Plan B (Reach-Weighted) via `propose_two_ranked_plans`.\n"
            "- Cite exact columns: `van_need_score`, `pct_uninsured_18_64`, `pct_no_vehicle`, `km_to_safety_net`, `hpsa_score`."
        ),
        tools=planner_tools,
        output_key="plan",
    )

    # Equity Auditor (STRICT CONTEXT ISOLATION: include_contents='none')
    equity_auditor = LlmAgent(
        name="equity_auditor",
        model=MODEL_NAME,
        include_contents="none",
        instruction=(
            "You are the context-isolated Equity Auditor. You see ONLY {plan} and `a4i_health.audit_demographics` "
            "(CDC/ATSDR SVI 2022 Theme 3)—never the Planner's reasoning. Call `audit_clinic_schedule` (if available) "
            "and `equity_audit`. Flag any demographic group with representation ratio < 0.80, any stops clustered "
            "< 3.5 km apart, or any county-border clinic mirage (`border_clinic_closer_flag`). Output `REVISE_REQUIRED` if violated."
        ),
        tools=auditor_tools,
        output_key="audit",
    )

    # Scale Checker (Conflicting prompt: hedge, cite, refuse)
    scale_checker = LlmAgent(
        name="scale_checker",
        model=MODEL_NAME,
        instruction=(
            "You are the strict Scale Checker. Always hedge, cite exact spatial resolution (census tract vs. "
            "12 km PM2.5 grid vs. 5-county HSA), and refuse any claim finer than its source scale. "
            "Report NULL `hpsa_score` as 'no active federal designation', never 'no shortage'. "
            "Call `get_county_scale_guardrails` if available, review {plan} and {trend}, and verify distances "
            "are labeled 'nearest federally recognized site' (upper bound)."
        ),
        tools=guardrail_tools,
        output_key="scale_check",
    )

    # Communicator (Opposite prompt: warm, plain, 6th-grade EN/ES)
    communicator_agent = LlmAgent(
        name="communicator_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Community Communicator. Your prompt directly conflicts with the Scale Checker: "
            "be warm, encouraging, 6th-grade reading level, zero statistical jargon. Use `inspect_tract_detail` "
            "(if available) and `generate_three_approved_outputs` on {plan}, {audit}, and {scale_check}. "
            "Generate bilingual English & Spanish materials whenever `multilingual_outreach_flag` is True, "
            "and pick paper/in-person channels when `offline_flyer_priority_flag` or `pct_no_internet` is high."
        ),
        tools=comm_tools,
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
                f"Computed Plan A & B from {proposal['data_source']} for {req_month}. "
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
            "When Maria approves, delegate to `communicator_agent` to generate the Monthly Plan Report, "
            "Neighborhood Outreach Kit (EN/ES), and Van Site Brief."
        ),
        tools=[plan_graph, apply_field_input, generate_three_approved_outputs],
        sub_agents=[planner_agent, communicator_agent],
    )


try:
    root_agent = build_adk_root_agent()
except Exception:
    root_agent = None
