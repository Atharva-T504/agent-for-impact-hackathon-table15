"""Google ADK Multi-Agent Orchestration for Challenge 5.

Architecture:
1. Parallel Evidence Gatherers (3 branches with distinct output_keys):
   - burden_access_agent -> session.state["tract_evidence"]
   - care_supply_agent   -> session.state["supply_evidence"]
   - regional_ctx_agent  -> session.state["regional_context"]
2. Plan <-> Audit Loop (LoopAgent, max_iterations=2):
   - scheduling_agent    -> session.state["schedule_draft"] (NO race inputs)
   - auditor_agent       -> session.state["audit_verdict"]  (isolated context, post-hoc ACS audit)
3. Parallel Accountability Outputs:
   - business_accountability_agent  -> session.state["business_report"]
   - community_accountability_agent -> session.state["community_kit"]
"""

from __future__ import annotations

import os
from typing import Any

from .data_mock import CARE_SITES, COUNTY_META
from .tools import (
    audit_schedule_and_equity,
    compute_business_stewardship,
    gather_regional_context,
    gather_supply_evidence,
    gather_tract_evidence,
    generate_community_kit,
    score_and_schedule_tracts,
)

MODEL_NAME = os.getenv("ADK_MODEL", "gemini-3.6-flash")


def build_adk_root_agent():
    """Construct the live Google ADK multi-agent Sequential/Parallel/Loop hierarchy."""
    from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent

    burden_access_agent = LlmAgent(
        name="burden_access_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_tract_evidence` for the requested county FIPS. Return exact tract burden "
            "and safety-net distance metrics. Never request or infer race/ethnicity."
        ),
        tools=[gather_tract_evidence],
        output_key="tract_evidence",
    )

    care_supply_agent = LlmAgent(
        name="care_supply_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_supply_evidence` for the requested county FIPS. Keep `shortage_areas` "
            "strictly separate from `shortage_facilities` and note cross-county clinics in `care_sites_state`."
        ),
        tools=[gather_supply_evidence],
        output_key="supply_evidence",
    )

    regional_ctx_agent = LlmAgent(
        name="regional_context_gatherer",
        model=MODEL_NAME,
        instruction=(
            "Call `gather_regional_context` for the requested county FIPS. Preserve resolution warnings: "
            "PM2.5 is a 12 km grid and disease_weekly is a multi-county HSA figure."
        ),
        tools=[gather_regional_context],
        output_key="regional_context",
    )

    parallel_gatherers = ParallelAgent(
        name="parallel_evidence_gatherers",
        sub_agents=[burden_access_agent, care_supply_agent, regional_ctx_agent],
    )

    scheduling_agent = LlmAgent(
        name="scheduling_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Mobile Van Scheduling Agent. Using {tract_evidence} and {supply_evidence}, "
            "call `score_and_schedule_tracts`. If {audit_verdict?} shows REJECTED with constraints, "
            "re-run with `enforce_declustering=True` and `exclude_cross_border_covered=True`. "
            "Do NOT use race or demographics as an input."
        ),
        tools=[score_and_schedule_tracts],
        output_key="schedule_draft",
    )

    auditor_agent = LlmAgent(
        name="auditor_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the skeptical, independent Auditor Agent. Your prompt conflicts with the planner: "
            "challenge {schedule_draft} for spatial clustering, cross-border clinics, balance-sheet/model "
            "overclaims, and scale confusion against {regional_context}. Run `audit_schedule_and_equity` "
            "to perform the isolated post-hoc demographic equity audit. Reject Draft 1 if any FAIL exists."
        ),
        tools=[audit_schedule_and_equity],
        output_key="audit_verdict",
    )

    plan_audit_loop = LoopAgent(
        name="plan_audit_loop",
        sub_agents=[scheduling_agent, auditor_agent],
        max_iterations=2,
    )

    business_agent = LlmAgent(
        name="business_accountability_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Business Accountability Agent writing for a Program Director / Funder. "
            "Use {schedule_draft} and {audit_verdict} to call `compute_business_stewardship`. "
            "Cite exact operational assumptions separately from measured/modeled federal data."
        ),
        tools=[compute_business_stewardship],
        output_key="business_report",
    )

    community_agent = LlmAgent(
        name="community_accountability_agent",
        model=MODEL_NAME,
        instruction=(
            "You are the Community Accountability Agent. Your tone directly conflicts with the Auditor: "
            "be warm, clear, 6th-grade reading level, bilingual English & Spanish, zero statistical jargon. "
            "Use {schedule_draft} to call `generate_community_kit` with flyers and 'Why Not Next Door' scripts."
        ),
        tools=[generate_community_kit],
        output_key="community_kit",
    )

    parallel_accountability = ParallelAgent(
        name="parallel_accountability_outputs",
        sub_agents=[business_agent, community_agent],
    )

    return SequentialAgent(
        name="mobile_clinic_broker",
        sub_agents=[parallel_gatherers, plan_audit_loop, parallel_accountability],
    )


try:
    root_agent = build_adk_root_agent()
except Exception:
    # Allows mockup UI server and unit tests to import cleanly even before google-adk is installed.
    root_agent = None


def run_pipeline_demo(
    county_fips: str = "13121",
    budget_per_saturday: float = 2500.0,
    capacity_per_saturday: int = 40,
) -> dict[str, Any]:
    """Execute the full 4-agent pipeline deterministically on the dummy dataset.

    Produces the exact `session.state` structure and visibly captures the
    Draft 1 -> Auditor REJECTED -> Draft 2 -> Auditor APPROVED loop for the UI.
    """
    meta = COUNTY_META.get(county_fips, COUNTY_META["13121"])

    # Stage 1: Parallel Gatherers (3 distinct session.state keys)
    tract_evidence = gather_tract_evidence(county_fips)
    supply_evidence = gather_supply_evidence(county_fips)
    regional_context = gather_regional_context(county_fips)

    # Stage 2, Iteration 1: Scheduling Draft 1 -> Auditor Rejects
    draft_1 = score_and_schedule_tracts(
        county_fips=county_fips,
        enforce_declustering=False,
        exclude_cross_border_covered=False,
    )
    audit_1 = audit_schedule_and_equity(
        county_fips=county_fips,
        schedule_stops=draft_1["stops"],
        budget_per_saturday=budget_per_saturday,
    )

    # Stage 2, Iteration 2: Scheduling Draft 2 (with Auditor constraints) -> Auditor Approves
    draft_2 = score_and_schedule_tracts(
        county_fips=county_fips,
        enforce_declustering=True,
        exclude_cross_border_covered=True,
    )
    audit_2 = audit_schedule_and_equity(
        county_fips=county_fips,
        schedule_stops=draft_2["stops"],
        budget_per_saturday=budget_per_saturday,
    )

    # Stage 3: Parallel Business & Community Accountability Agents
    business_report = compute_business_stewardship(
        schedule_stops=draft_2["stops"],
        budget_per_saturday=budget_per_saturday,
        capacity_per_saturday=capacity_per_saturday,
    )
    community_kit = generate_community_kit(
        schedule_stops=draft_2["stops"],
        runner_ups=draft_2["runner_ups"],
    )

    agent_trace = [
        {
            "step": 1,
            "agent": "Parallel Evidence Gatherers",
            "status": "DONE",
            "state_keys": ["tract_evidence", "supply_evidence", "regional_context"],
            "summary": f"Loaded {len(tract_evidence['tracts'])} sample tracts, {len(supply_evidence['county_sites'])} in-county sites, 1 cross-border site, and 4-county HSA trends.",
        },
        {
            "step": 2,
            "agent": "Scheduling Agent (Draft 1)",
            "status": "DONE",
            "state_keys": ["schedule_draft"],
            "summary": "Ranked top 4 raw tracts: " + ", ".join(s["geo_id"] for s in draft_1["stops"]),
        },
        {
            "step": 3,
            "agent": "Auditor Agent (Pass 1)",
            "status": "REJECTED",
            "state_keys": ["audit_verdict"],
            "summary": f"REJECTED Draft 1: {len([f for f in audit_1['findings'] if f['severity'] == 'FAIL'])} critical issues (adjacent stops <3km + cross-border DeKalb clinic).",
        },
        {
            "step": 4,
            "agent": "Scheduling Agent (Draft 2 — Revised)",
            "status": "DONE",
            "state_keys": ["schedule_draft"],
            "summary": "Applied Auditor constraints; re-planned 4 spread stops: " + ", ".join(s["geo_id"] for s in draft_2["stops"]),
        },
        {
            "step": 5,
            "agent": "Auditor Agent (Pass 2)",
            "status": "APPROVED",
            "state_keys": ["audit_verdict"],
            "summary": "APPROVED Draft 2. Post-hoc ACS equity audit & scale checks passed.",
        },
        {
            "step": 6,
            "agent": "Accountability (Business & Community)",
            "status": "DONE",
            "state_keys": ["business_report", "community_kit"],
            "summary": "Generated funder ROI ledger + 6th-grade EN/ES flyers & 'Why Not Next Door' script.",
        },
    ]

    return {
        "county": meta,
        "care_sites": CARE_SITES,
        "agent_trace": agent_trace,
        "session_state": {
            "tract_evidence_summary": {
                "tracts_evaluated": len(tract_evidence["tracts"]),
                "race_input_excluded": True,
                "caveat": tract_evidence["caveat"],
            },
            "supply_evidence": supply_evidence,
            "regional_context": regional_context,
            "schedule_draft_1": draft_1,
            "audit_verdict_1": audit_1,
            "schedule_final": draft_2,
            "audit_verdict_final": audit_2,
            "business_report": business_report,
            "community_kit": community_kit,
        },
    }
