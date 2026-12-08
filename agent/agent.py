"""8-Agent Google ADK Architecture with Multi-Model Gemini 4 Orchestration.

Aligned with Data Lane Handoff (`data/DATA_LANE_HANDOFF.md`), Team Build Plan, and PRD.

Gemini 4 Model Tiering (Verified on Vertex AI `global` endpoint):
- FAST_MODEL (`gemini-4-hydrogen`): Parallel data-gathering worker agents
  1. `burden_agent`        -> writes `state.burden`
  2. `access_agent`        -> writes `state.access`
  3. `trend_agent`         -> writes `state.trend`
- BALANCED_MODEL (`gemini-4-neon`): Interactive coordination, multi-plan synthesis & bilingual copy
  4. `coordinator_root`    -> root orchestrator, Escalation Gate & Explicit Consent Gate
  5. `planner_agent`       -> Plan A (Severity) vs Plan B (Reach) + Draft 1 -> Draft 2 revision
  6. `communicator_agent`  -> 6th-grade EN/ES outreach kit, monthly report & van site brief
- REASONING_MODEL (`gemini-4-carbon`): Deep adversarial auditing & epistemic scale verification
  7. `equity_auditor`      -> strict `include_contents='none'` isolation, 0.80 four-fifths audit (`state.audit`)
  8. `scale_checker`       -> conflicting skeptic prompt enforcing 4 spatial resolutions (`state.scale_check`)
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

# Multi-tier Gemini 4 model selection (each overridable via env var; ADK_MODEL overrides default fast/balanced if set)
FAST_MODEL = os.getenv("ADK_FAST_MODEL", "gemini-4-hydrogen")
BALANCED_MODEL = os.getenv("ADK_BALANCED_MODEL", "gemini-4-neon")
REASONING_MODEL = os.getenv("ADK_REASONING_MODEL", "gemini-4-carbon")
MCP_TOOLBOX_URL = os.getenv("MCP_TOOLBOX_URL", "")

AGENT_MODEL_MAP: dict[str, str] = {
    "burden_agent": FAST_MODEL,
    "access_agent": FAST_MODEL,
    "trend_agent": FAST_MODEL,
    "coordinator_root": BALANCED_MODEL,
    "planner_agent": BALANCED_MODEL,
    "communicator_agent": BALANCED_MODEL,
    "equity_auditor": REASONING_MODEL,
    "scale_checker": REASONING_MODEL,
}

# Gemini 4 & 3.x models on Vertex AI live on the `global` endpoint (regional `us-central1` 404s)
if any(m.startswith(("gemini-4", "gemini-3")) for m in AGENT_MODEL_MAP.values()):
    if os.environ.get("GOOGLE_CLOUD_LOCATION", "").lower() in ("", "us-central1"):
        os.environ["GOOGLE_CLOUD_LOCATION"] = "global"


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
    from google.adk.workflow import JoinNode, RetryConfig, START, node
    from google.genai import types

    low_thinking_cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="LOW")
    )
    med_thinking_cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM")
    )

    # Ensure Vertex AI global endpoint stays active if a caller reset GOOGLE_CLOUD_LOCATION
    if any(m.startswith(("gemini-4", "gemini-3")) for m in AGENT_MODEL_MAP.values()):
        if os.environ.get("GOOGLE_CLOUD_LOCATION", "").lower() in ("", "us-central1"):
            os.environ["GOOGLE_CLOUD_LOCATION"] = "global"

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

    # -------------------------------------------------------------------------
    # TIER 1: Parallel Evidence Gatherers (`gemini-4-hydrogen` — fast workers)
    # Every parallel branch writes to a distinct `output_key` so state never clobbers.
    # -------------------------------------------------------------------------
    burden_agent = LlmAgent(
        name="burden_agent",
        model=FAST_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Census-Tract Burden & Mobility Gatherer for Cook County, IL (FIPS `17031`).\n"
            "1. Call `gather_tract_evidence` with `county_fips='17031'`.\n"
            "2. Summarize top unmet-need signals from `a4i_health.v_planner_siting`: working-age uninsured "
            "(`pct_uninsured_18_64` / `pct_uninsured`, CDC PLACES 2025 modeled prevalence), missed routine checkups "
            "(`100 - pct_checkup`, noting low `pct_checkup` = worse unmet need), chronic screenable conditions "
            "(diabetes, high BP, asthma, COPD), and mobility barriers (`pct_no_vehicle` from SVI, `pct_lack_transport`, "
            "`pct_mobility_difficulty`, `pct_limited_english`, `pct_no_internet`).\n"
            "3. STRICT GUARDRAILS: Never invent or compute numbers yourself. Never request, infer, or output "
            "race/ethnicity (`SVI Theme 3` and `RPL_THEMES` are banned as model inputs). Tag all PLACES figures "
            "as `modeled census-tract prevalence` (never patient headcounts)."
        ),
        tools=[gather_tract_evidence, *mcp_tools],
        output_key="burden",
    )

    access_agent = LlmAgent(
        name="access_agent",
        model=FAST_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Safety-Net Supply & Shortage Gatherer for Cook County, IL (FIPS `17031`).\n"
            "1. Call `gather_supply_evidence` with `county_fips='17031'`.\n"
            "2. Summarize facility supply from `care_sites_state` (including weekly operating hours "
            "`TOT_OPER_HR_PER_WEEK`, special-population flags, and cross-county border FQHCs) alongside "
            "Cook County's 498 live federal `shortage_areas` (`hpsa_score`).\n"
            "3. STRICT GUARDRAILS: Keep `shortage_areas` (underserved neighborhood polygons — a siting signal) "
            "strictly separate from `shortage_facilities` (32 designated clinics/jails where care already is — "
            "NEVER UNION them). Label all distances as straight-line upper bounds to the 'nearest federally "
            "recognized site' (CMS/HRSA only; county/free clinics and pharmacies are excluded)."
        ),
        tools=[gather_supply_evidence, *mcp_tools],
        output_key="access",
    )

    trend_agent = LlmAgent(
        name="trend_agent",
        model=FAST_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Regional Surveillance & Environmental Context Gatherer for Cook County, IL (`17031`).\n"
            "1. Call `trend_summary` with `county_fips='17031'` (and `get_county_scale_guardrails` if available).\n"
            "2. Report the 201-week NSSP emergency-department respiratory baseline (trailing 8-week mean + 1.5 SD "
            "and 2-week slope for Influenza, COVID-19, and RSV) and whether `needs_trend_escalation` is triggered.\n"
            "3. STRICT SCALE GUARDRAILS: Explicitly tag `disease_weekly` as `Multi-County Health Service Area (HSA)` "
            "and `exposure_tracts` PM2.5 as `12 km EPA modeling grid wearing a tract ID`. State clearly that both "
            "are used ONLY for Saturday timing and outreach poster lead messaging—NEVER to rank neighborhoods."
        ),
        tools=guardrail_tools,
        output_key="trend",
    )

    # -------------------------------------------------------------------------
    # TIER 2: Balanced Synthesis & Bilingual Copy (`gemini-4-neon`)
    # -------------------------------------------------------------------------
    planner_agent = LlmAgent(
        name="planner_agent",
        model=BALANCED_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Epidemiological Van Planner for Maria in Cook County, IL (`17031`).\n"
            "Using evidence in `{burden?}`, `{access?}`, `{trend?}`, and Maria's approved `{field_inputs?}`, "
            "build defensible, race-blind 4-Saturday mobile screening schedules:\n"
            "1. SELF-CORRECTION LOOP: If `propose_clinic_schedule` is in your tools and `{audit?}` is empty, "
            "first run Draft 1 (`min_spacing_km=0.0, use_naive_incounty_distance=True`) so the Auditor can inspect "
            "naive clustering and county-border clinic mirages; if `{audit?}` contains `REVISE_REQUIRED` or "
            "flagged border/clustered tracts, re-run Draft 2 with `min_spacing_km=4.5, use_naive_incounty_distance=False` "
            "and `exclude_tract_ids` set to any flagged mirage tracts.\n"
            "2. TWO COMPLEMENTARY PLANS: Call `propose_two_ranked_plans` to present both:\n"
            "   - **Plan A (Severity-First / Need Score):** `0.40 * Unmet Care Need + 0.35 * Safety-Net Access Gap + "
            "0.25 * Mobility Barrier`, using `hpsa_score` as tiebreaker.\n"
            "   - **Plan B (Reach-Weighted):** Weights Need Score by `est_uninsured_pop` so high-volume tracts surface.\n"
            "3. ETHICAL & DATA GUARDRAILS:\n"
            "   - NEVER use race/ethnicity as a ranking input.\n"
            "   - Never do mental math; quote exact deterministic tool numbers (`need_score`, `reach_score`, "
            "`pct_uninsured`, `pct_no_vehicle`, `km_to_safety_net`, `hpsa_score`).\n"
            "   - Respect approved `low_turnout` notes by pivoting language/channel rather than punishing the tract."
        ),
        tools=planner_tools,
        output_key="plan",
    )

    communicator_agent = LlmAgent(
        name="communicator_agent",
        model=BALANCED_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Community Health Communicator. Your system instructions INTENTIONALLY CONFLICT with "
            "the `scale_checker` and `equity_auditor`: write Resident Flyers & CHW Scripts in warm, welcoming, "
            "plain 6th-grade language (zero statistical jargon, no 'CI', 'percentile', or 'HSA' on resident flyers).\n"
            "1. Call `generate_three_approved_outputs` (and `inspect_tract_detail` if needed for specific stops) "
            "using `{plan?}`, `{audit?}`, and `{scale_check?}`.\n"
            "2. Produce all three approval-locked deliverables:\n"
            "   - **Monthly Plan Report** (for Maria, clinic director & funders): 4 stops, why each beat the runner-up, "
            "approved field inputs, honest data limitations, and full post-hoc Equity Audit ratios.\n"
            "   - **Neighborhood Outreach Kit** (for CHWs & partner sites): Warm 6th-grade English & Spanish posters/SMS "
            "(whenever `pct_limited_english >= 10%` or `multilingual_outreach_flag=True`), delivery channel matched to "
            "`pct_no_internet` (paper flyers + in-person churches/partners when `>= 25%`), and 2-weeks-out / week-of timing.\n"
            "   - **Van Site Brief** (for Nurse Practitioner & Driver): Tract aggregate profile (places, NEVER individual "
            "patients), top screenable conditions to prep supplies for, and 3 nearest federally recognized safety-net "
            "referral clinics with `tot_oper_hr_per_week` and special-population program flags."
        ),
        tools=comm_tools,
        output_key="outputs",
    )

    # -------------------------------------------------------------------------
    # TIER 3: Deep Adversarial Audit & Scale Verification (`gemini-4-carbon`)
    # Uses Google's strongest reasoning model for strict structural & epistemic checks.
    # -------------------------------------------------------------------------
    equity_auditor = LlmAgent(
        name="equity_auditor",
        model=REASONING_MODEL,
        generate_content_config=med_thinking_cfg,
        include_contents="none",
        instruction=(
            "You are the Context-Isolated Equity & Structural Rigor Auditor (`include_contents='none'`).\n"
            "You are structurally isolated from the Planner's conversation history so you will never rationalize "
            "its choices. You are the ONLY agent permitted to inspect post-hoc racial/ethnic demographic data "
            "(`a4i_health.audit_demographics` / Census ACS).\n"
            "1. Read `{plan?}` and call `audit_clinic_schedule` (passing the 4 selected 11-digit `geo_id`s if available) "
            "and/or `equity_audit`.\n"
            "2. Rigorously evaluate three mandatory criteria:\n"
            "   - **Spatial De-Clustering:** Flag `REVISE_REQUIRED` if any two Saturday stops sit `< 3.5 km` apart.\n"
            "   - **County-Border Clinic Mirage:** Flag `REVISE_REQUIRED` if a stop appears far from in-county care "
            "but sits `< 3.5 km` from a cross-border safety-net clinic in `care_sites_state` (`border_clinic_closer_flag`).\n"
            "   - **Federal Four-Fifths (0.80) Equity Benchmark:** Compare population-weighted demographic shares of "
            "the 4 stops against Cook County's baseline. Flag `EQUITY_AUDIT_DISAGREEMENT` for ANY group with "
            "representation ratio `< 0.80`—report uncomfortable disparities transparently rather than hiding them.\n"
            "3. Output a structured audit verdict (`APPROVED` or `REVISE_REQUIRED`), exact parity ratios, and "
            "concrete revision constraints."
        ),
        tools=auditor_tools,
        output_key="audit",
    )

    scale_checker = LlmAgent(
        name="scale_checker",
        model=REASONING_MODEL,
        generate_content_config=med_thinking_cfg,
        instruction=(
            "You are the Epistemic & Spatial Scale Checker. Your prompt INTENTIONALLY CONFLICTS with "
            "`communicator_agent`: be skeptical, hedge every estimate, cite exact spatial resolution, and "
            "REFUSE any claim finer than its underlying data source.\n"
            "1. Review `{plan?}` and `{trend?}` (calling `get_county_scale_guardrails` if available).\n"
            "2. Audit all claims against the 4 federal data resolutions and 9 known defects:\n"
            "   - **Census Tract (`burden_tracts`):** CDC PLACES values are modeled small-area prevalence estimates, "
            "NEVER exact patient counts; flag adjacent stops with overlapping `_crude95ci` or score ties.\n"
            "   - **Facility Point (`tract_access`, `care_sites_state`):** Straight-line `ST_DISTANCE` is an UPPER BOUND "
            "to the 'nearest federally recognized site' (CMS/HRSA)—never call it 'nearest care' (county/free clinics "
            "and pharmacies are excluded for PII/licensing).\n"
            "   - **Federal Shortage Polygons (`shortage_areas`):** Report NULL/0 `hpsa_score` as 'no active federal "
            "designation', NEVER 'no provider shortage', and verify `shortage_facilities` (which includes MCC-Chicago "
            "federal jail) was never merged.\n"
            "   - **12 km Grid (`exposure_tracts`) & Multi-County HSA (`disease_weekly`):** Reject any statement claiming "
            "PM2.5 or COVID/flu/RSV is rising or worse in a specific neighborhood.\n"
            "3. Output `SCALE_APPROVED` or `SCALE_VIOLATION` with required disclaimers and escalation flags."
        ),
        tools=guardrail_tools,
        output_key="scale_check",
    )

    # -------------------------------------------------------------------------
    # Deterministic Workflow Graph (`plan_graph`) wrapped as a Tool on Coordinator
    # Uses explicit `seed_plan_request` (PlanRequest -> str) and `JoinNode` barriers
    # so parallel branches synchronize cleanly and produce exactly 1 terminal output.
    # -------------------------------------------------------------------------
    @node
    async def seed_plan_request(ctx: Context, node_input: PlanRequest):
        """Validate PlanRequest, seed month_label into state, and emit str prompt to gatherers."""
        ctx.state["month_label"] = node_input.month_label
        return Event(
            message=f"Gather Cook County (17031) burden, access, and regional trend evidence for {node_input.month_label}."
        )

    @node
    async def prepare_plan_context_node(ctx: Context):
        """Barrier callback after all 3 gatherers complete; seeds compact deterministic scores into state."""
        req_month = ctx.state.get("month_label", "January 2027")
        field_inputs = ctx.state.get("field_inputs", [])
        proposal = propose_two_ranked_plans(month_label=req_month, approved_field_notes=field_inputs)
        escalations = proposal["plans"]["plan_a"]["audit"]["escalations"]
        ctx.state["deterministic_plan"] = {
            "data_source": proposal["data_source"],
            "plan_a_stops": [
                {
                    "sat": s["saturday_number"],
                    "geo_id": s["geo_id"],
                    "neighborhood": s["neighborhood"],
                    "need_score": s["need_score"],
                    "pct_uninsured": s["pct_uninsured"],
                    "pct_no_vehicle": s["pct_no_vehicle"],
                    "km_to_safety_net": s["km_to_safety_net"],
                }
                for s in proposal["plans"]["plan_a"]["stops"]
            ],
            "plan_b_stops": [
                {
                    "sat": s["saturday_number"],
                    "geo_id": s["geo_id"],
                    "neighborhood": s["neighborhood"],
                    "reach_score": s["reach_score"],
                    "est_uninsured_pop": s["est_uninsured_pop"],
                }
                for s in proposal["plans"]["plan_b"]["stops"]
            ],
            "equity_ratios_plan_a": proposal["plans"]["plan_a"]["audit"]["equity_audit"]["representation_ratios"],
        }
        ctx.state["needs_escalation"] = bool(escalations)
        ctx.state["escalation_reason"] = escalations[0]["message"] if escalations else ""
        return Event(
            message=(
                f"Evidence gathered from {proposal['data_source']} for {req_month}. "
                "Synthesize Plan A (Severity-First) and Plan B (Reach-Weighted)."
            )
        )

    @node
    async def finalize_workflow_node(ctx: Context):
        """Single terminal node after Equity Auditor and Scale Checker complete."""
        return Event(
            message=(
                f"Workflow complete for {ctx.state.get('month_label', 'January 2027')}. "
                f"needs_escalation={ctx.state.get('needs_escalation', False)} | "
                f"escalation_reason={ctx.state.get('escalation_reason', 'none')}"
            )
        )

    join_evidence = JoinNode(name="join_evidence")

    plan_graph = Workflow(
        name="plan_graph",
        description=(
            "Runs parallel evidence gathering (Burden, Access, Trend), deterministic Cook County "
            "scoring, Planner synthesis (Plan A & Plan B), isolated Equity Audit (0.80 benchmark), and Scale Checker."
        ),
        input_schema=PlanRequest,
        timeout=120.0,
        retry_config=RetryConfig(max_attempts=4, initial_delay=2.0, backoff_factor=2.0),
        edges=[
            (START, seed_plan_request),
            (seed_plan_request, (burden_agent, access_agent, trend_agent)),
            ((burden_agent, access_agent, trend_agent), join_evidence, prepare_plan_context_node),
            (prepare_plan_context_node, planner_agent),
            (planner_agent, equity_auditor),
            (equity_auditor, scale_checker),
            (scale_checker, finalize_workflow_node),
        ],
    )

    # Root Coordinator LlmAgent (`gemini-4-neon`) wrapping Workflow as a tool
    return LlmAgent(
        name="coordinator_root",
        model=BALANCED_MODEL,
        generate_content_config=low_thinking_cfg,
        instruction=(
            "You are the Van Planner Coordinator helping Maria, outreach lead at a Cook County (`17031`) "
            "community health center, schedule 1 mobile screening van across 4 Saturdays.\n"
            "Follow these exact operational rules:\n"
            "1. PROPOSE: Invoke `plan_graph` (passing `month_label`, e.g. `'January 2027'`) to execute "
            "parallel data gathering, deterministic scoring, Planner synthesis, isolated Equity Audit, and "
            "Scale Checker. Do NOT transfer to another agent when proposing plans—summarize **Plan A "
            "(Severity-First)** and **Plan B (Reach-Weighted)** directly for Maria from `{plan?}`, `{audit?}`, "
            "and `{scale_check?}`, citing exact spatial scales (`census tract`, `nearest federally recognized site`, `5-county HSA`).\n"
            "2. NON-BLOCKING ESCALATION GATE: If `{needs_escalation?}` is True (e.g., 0.80 equity disparity ratio, "
            "confidence-interval ties, or 201-week HSA flu surge), surface `{escalation_reason?}` prominently and ask "
            "Maria how she wants to weigh the trade-off.\n"
            "3. EXPLICIT CONSENT FOR FIELD INPUT: If Maria shares field knowledge (e.g., 'low turnout in Pilsen', "
            "'Cicero Ave construction'), call `apply_field_input`, restate the rule (checking `pct_limited_english` "
            "& `pct_no_internet` first on low turnout so unreached communities are never punished), and ask: "
            "'Add this to the decision?' NEVER alter the schedule until Maria explicitly confirms Yes.\n"
            "4. PLACES, NOT PEOPLE: Never provide individual clinical advice, triage, or diagnosis. ONLY when Maria "
            "explicitly approves a plan, delegate to `communicator_agent` (or call `generate_three_approved_outputs`) "
            "to deliver the Monthly Plan Report, EN/ES Neighborhood Outreach Kit, and Van Site Brief."
        ),
        tools=[plan_graph, apply_field_input, generate_three_approved_outputs],
        sub_agents=[communicator_agent],
    )


try:
    root_agent = build_adk_root_agent()
except Exception:
    root_agent = None
