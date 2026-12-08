"""Google ADK Multi-Agent Orchestration for Cook County Van Planner PRD.

Architecture:
1. Parallel Evidence Gatherers (3 distinct session.state output_keys):
   - burden_access_gatherer   -> session.state["tract_evidence"]
   - care_supply_gatherer     -> session.state["supply_evidence"]
   - regional_context_gatherer -> session.state["regional_context"]
2. Plan <-> Isolated Auditor Loop (LoopAgent, max_iterations=2):
   - scheduling_planner (NO race inputs, supports Maria's consented field notes) -> session.state["plans_proposal"]
   - equity_scale_auditor (isolated ACS demographic audit + _crude95ci tie check) -> session.state["audit_verdict"]
3. Approved Output Generator (runs after Maria approves):
   - report_and_brief_agent   -> session.state["monthly_report_and_brief"]
   - community_outreach_agent -> session.state["outreach_kit"]
"""

from __future__ import annotations

import os

from .tools import (
    audit_plan_and_equity,
    gather_regional_context,
    gather_supply_evidence,
    gather_tract_evidence,
    generate_three_approved_outputs,
    parse_field_note_for_consent,
    propose_two_ranked_plans,
)

MODEL_NAME = os.getenv("ADK_MODEL", "gemini-2.5-flash")


def build_adk_root_agent():
    """Construct the Google ADK multi-agent hierarchy."""
    from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent

    burden_gatherer = LlmAgent(
        name="burden_access_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_tract_evidence` for Cook County (17031). Return race-free tract burden, "
            "no-vehicle shares, and straight-line upper-bound distances. Never request race."
        ),
        tools=[gather_tract_evidence],
        output_key="tract_evidence",
    )

    supply_gatherer = LlmAgent(
        name="care_supply_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_supply_evidence` for Cook County (17031). Include weekly operating hours, "
            "homeless/public-housing/school-based flags, and live shortage_areas (never mix with shortage_facilities)."
        ),
        tools=[gather_supply_evidence],
        output_key="supply_evidence",
    )

    regional_gatherer = LlmAgent(
        name="regional_context_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_regional_context` for Cook County (17031). Tag disease_weekly as multi-county HSA "
            "and PM2.5 as a 12 km grid—for timing and poster messaging only, never tract ranking."
        ),
        tools=[gather_regional_context],
        output_key="regional_context",
    )

    parallel_gatherers = ParallelAgent(
        name="parallel_evidence_gatherers",
        sub_agents=[burden_gatherer, supply_gatherer, regional_gatherer],
    )

    planner_agent = LlmAgent(
        name="scheduling_planner",
        model=MODEL_NAME,
        instruction=(
            "You are Van Planner for Maria in Cook County. Using {tract_evidence} and {supply_evidence}, "
            "call `propose_two_ranked_plans` to produce Plan A and Plan B. If Maria enters field notes, "
            "call `parse_field_note_for_consent` and NEVER alter the plan until she confirms 'Add this to the decision?'."
        ),
        tools=[propose_two_ranked_plans, parse_field_note_for_consent],
        output_key="plans_proposal",
    )

    auditor_agent = LlmAgent(
        name="equity_scale_auditor",
        model=MODEL_NAME,
        instruction=(
            "You are the isolated Auditor. Your instructions conflict with the planner: challenge {plans_proposal} "
            "using `audit_plan_and_equity` on isolated demographic data, flag _crude95ci ties, and verify scale tags "
            "against {regional_context}. Report uncomfortable demographic skews honestly."
        ),
        tools=[audit_plan_and_equity],
        output_key="audit_verdict",
    )

    plan_audit_loop = LoopAgent(
        name="plan_audit_loop",
        sub_agents=[planner_agent, auditor_agent],
        max_iterations=2,
    )

    outreach_agent = LlmAgent(
        name="community_outreach_agent",
        model=MODEL_NAME,
        instruction=(
            "Your tone conflicts with the Auditor: write warm, 6th-grade plain-language English/Spanish "
            "posters, SMS/paper channel picks by pct_no_internet, and Van Site Briefs via `generate_three_approved_outputs` "
            "once Maria approves {plans_proposal}."
        ),
        tools=[generate_three_approved_outputs],
        output_key="approved_outputs",
    )

    return SequentialAgent(
        name="cook_county_van_planner",
        sub_agents=[parallel_gatherers, plan_audit_loop, outreach_agent],
    )


try:
    root_agent = build_adk_root_agent()
except Exception:
    root_agent = None
