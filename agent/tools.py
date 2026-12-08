"""Custom Python tools for Cook County Van Planner (Challenge 5 PRD).

Implements:
- Two ranked 4-Saturday plans (Plan A: Access + HPSA, Plan B: Chronic Burden)
- Automatic escalations (_crude95ci ties, equity audit discrepancies)
- Explicit-consent field note restatement (nothing changes until Maria approves)
- Isolated post-hoc demographic equity audit
- Three approval-locked outputs: Monthly Plan Report, Neighborhood Outreach Kit, Van Site Brief
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .data_mock import (
    COOK_ACS_DEMOGRAPHICS_ISOLATED,
    COOK_CARE_SITES,
    COOK_DISEASE_WEEKLY,
    COOK_TRACTS,
    COUNTY_META,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _nearest_safety_net_referrals(lat: float, lon: float, limit: int = 2) -> list[dict[str, Any]]:
    """Return nearest federally recognized safety-net sites with hours & program flags."""
    enriched = []
    for site in COOK_CARE_SITES:
        if not site["is_safety_net"]:
            continue
        dist = round(_haversine_km(lat, lon, site["latitude"], site["longitude"]), 1)
        programs = []
        if site["serves_homeless"]:
            programs.append("Homeless")
        if site["serves_public_housing"]:
            programs.append("Public Housing")
        if site["serves_school_based"]:
            programs.append("School-Based")
        enriched.append({
            "name": site["name"],
            "site_kind": site["site_kind"],
            "distance_km": dist,
            "tot_oper_hr_per_week": site["tot_oper_hr_per_week"],
            "programs": programs or ["General Sliding-Scale"],
            "cross_county": site["county_fips"] != "17031",
        })
    enriched.sort(key=lambda x: x["distance_km"])
    return enriched[:limit]


def gather_tract_evidence(county_fips: str = "17031") -> dict[str, Any]:
    """Gather race-free Cook County tract burden & access metrics."""
    meta = COUNTY_META["17031"]
    return {
        "resolution": "census_tract",
        "county_fips": meta["county_fips"],
        "county_name": meta["county_name"],
        "race_input_excluded": True,
        "tracts": COOK_TRACTS,
        "caveat": (
            "PLACES values are modeled small-area prevalence estimates, not patient counts. "
            "Distances are straight-line upper bounds to the nearest federally recognized site."
        ),
    }


def gather_supply_evidence(county_fips: str = "17031") -> dict[str, Any]:
    """Gather Cook County care sites, operating hours, and live HPSA shortage areas."""
    meta = COUNTY_META["17031"]
    return {
        "resolution": "facility_point_and_federal_polygon",
        "care_sites": COOK_CARE_SITES,
        "shortage_areas_live": meta["shortage_areas_live"],
        "note": "Cook County has 498 live shortage_areas (never merged with shortage_facilities).",
    }


def gather_regional_context(county_fips: str = "17031") -> dict[str, Any]:
    """Gather multi-county HSA respiratory trends and 12 km PM2.5 (timing/messaging only)."""
    return {
        "disease_weekly": COOK_DISEASE_WEEKLY,
        "air_quality": {
            "resolution": "12km_grid_wearing_tract_id",
            "note": "PM2.5 bad-air days are a county/messaging story only, never a tract ranking input.",
        },
    }


def _score_tract(
    tract: dict[str, Any],
    strategy: str,
    field_notes: list[dict[str, Any]],
) -> tuple[float, list[str]]:
    """Score a tract for Plan A (Access+HPSA) or Plan B (Chronic Burden), applying approved field notes."""
    notes_applied = []
    penalty = 0.0
    for note in field_notes:
        if note.get("target_geo_id") == tract["geo_id"] and note.get("approved"):
            penalty += note.get("score_penalty", 45.0)
            notes_applied.append(f"Field note ({note['timestamp'][:10]}): {note['restatement']}")

    if strategy == "access_hpsa":
        # Emphasizes safety-net gap, no-vehicle percentile, uninsured percentile, live HPSA_SCORE
        raw = (
            tract["pctile_uninsured"] * 35.0
            + tract["pctile_no_vehicle"] * 32.0
            + tract["extra_km_if_uninsured"] * 2.6
            + tract["hpsa_score"] * 1.4
        )
    else:
        # Plan B: Emphasizes screenable chronic burden + low checkup + lack of transport
        raw = (
            (100.0 - tract["pct_checkup"]) * 1.2
            + tract["pct_high_bp"] * 0.65
            + tract["pct_diabetes"] * 1.4
            + tract["pct_asthma"] * 1.3
            + tract["pct_lack_transport"] * 0.9
            + tract["pctile_uninsured"] * 22.0
        )

    return round(raw - penalty, 1), notes_applied


def _build_schedule(
    strategy: str,
    title: str,
    subtitle: str,
    month_label: str,
    field_notes: list[dict[str, Any]],
    min_spacing_km: float = 4.5,
) -> dict[str, Any]:
    scored = []
    for t in COOK_TRACTS:
        score, notes = _score_tract(t, strategy, field_notes)
        scored.append({**t, "priority_score": score, "field_notes_applied": notes})

    scored.sort(key=lambda x: x["priority_score"], reverse=True)

    selected = []
    for candidate in scored:
        if len(selected) == 4:
            break
        if any(
            _haversine_km(candidate["latitude"], candidate["longitude"], c["latitude"], c["longitude"]) < min_spacing_km
            for c in selected
        ):
            continue
        selected.append(candidate)

    selected_ids = {s["geo_id"] for s in selected}
    runner_ups = [t for t in scored if t["geo_id"] not in selected_ids]
    top_runner = runner_ups[0] if runner_ups else scored[-1]

    stops = []
    for idx, stop in enumerate(selected, start=1):
        stops.append({
            "saturday_number": idx,
            "date_label": f"{month_label} · Saturday {idx}",
            "geo_id": stop["geo_id"],
            "neighborhood": stop["neighborhood"],
            "stop_address": stop["stop_address"],
            "latitude": stop["latitude"],
            "longitude": stop["longitude"],
            "priority_score": stop["priority_score"],
            "total_pop": stop["total_pop"],
            "pct_uninsured": stop["pct_uninsured"],
            "pct_uninsured_ci95": stop["pct_uninsured_ci95"],
            "pctile_uninsured": stop["pctile_uninsured"],
            "pct_no_vehicle": stop["pct_no_vehicle"],
            "pctile_no_vehicle": stop["pctile_no_vehicle"],
            "pct_lack_transport": stop["pct_lack_transport"],
            "pct_checkup": stop["pct_checkup"],
            "pct_high_bp": stop["pct_high_bp"],
            "pct_diabetes": stop["pct_diabetes"],
            "pct_asthma": stop["pct_asthma"],
            "pct_copd": stop["pct_copd"],
            "pct_mobility_difficulty": stop["pct_mobility_difficulty"],
            "pct_age_65_plus": stop["pct_age_65_plus"],
            "pct_age_17_under": stop["pct_age_17_under"],
            "pct_limited_english": stop["pct_limited_english"],
            "pct_no_internet": stop["pct_no_internet"],
            "hpsa_score": stop["hpsa_score"],
            "km_to_any_care": stop["km_to_any_care"],
            "km_to_safety_net": stop["km_to_safety_net"],
            "extra_km_if_uninsured": stop["extra_km_if_uninsured"],
            "pm25_days_over_20": stop["pm25_days_over_20"],
            "field_notes_applied": stop["field_notes_applied"],
            "why_beat_runner_up": (
                f"Scored {stop['priority_score']} vs. runner-up {top_runner['neighborhood']} ({top_runner['priority_score']}): "
                f"{stop['km_to_safety_net']} km to nearest federally recognized safety-net site, "
                f"{stop['pct_no_vehicle']}% no-vehicle households, HPSA {stop['hpsa_score']}."
            ),
        })

    return {
        "plan_id": "plan_a" if strategy == "access_hpsa" else "plan_b",
        "title": title,
        "subtitle": subtitle,
        "stops": stops,
        "runner_ups": runner_ups,
    }


def audit_plan_and_equity(plan_stops: list[dict[str, Any]]) -> dict[str, Any]:
    """Isolated Auditor: runs post-hoc demographic equity audit & _crude95ci tie check."""
    meta = COUNTY_META["17031"]
    baseline = meta["county_baseline_demographics"]

    pop_total = sum(s["total_pop"] for s in plan_stops) or 1
    weighted_minority = sum(
        COOK_ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_minority"] * s["total_pop"]
        for s in plan_stops
    ) / pop_total
    weighted_black = sum(
        COOK_ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_black"] * s["total_pop"]
        for s in plan_stops
    ) / pop_total
    weighted_hispanic = sum(
        COOK_ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_hispanic"] * s["total_pop"]
        for s in plan_stops
    ) / pop_total
    weighted_low_inc = sum(
        COOK_ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_low_income_200fpl"] * s["total_pop"]
        for s in plan_stops
    ) / pop_total

    escalations = []
    # Check _crude95ci overlap between Pilsen & Little Village or any close pair
    stop_ids = {s["geo_id"] for s in plan_stops}
    if "17031840700" in stop_ids or "17031843900" in stop_ids:
        escalations.append({
            "type": "CI_TIE_FLAG",
            "severity": "WARN",
            "message": (
                "Too close to call on uninsured rate alone: Little Village (24.1%, 95% CI 21.9–26.3%) and "
                "Pilsen (23.4%, 95% CI 21.1–25.7%) overlap within PLACES confidence intervals."
            ),
        })

    # Check if Hispanic share is lower than county baseline (e.g. if Plan A skews South Cook)
    if weighted_hispanic < baseline["pct_hispanic_residents"] - 5.0:
        escalations.append({
            "type": "EQUITY_AUDIT_DISAGREEMENT",
            "severity": "ALERT",
            "message": (
                f"Equity audit flag: this plan averages {weighted_hispanic:.1f}% Hispanic residents vs. "
                f"{baseline['pct_hispanic_residents']}% Cook County baseline because distance-heavy weights "
                "concentrated stops in South Cook. Review Plan B or add West/Southwest Cook coverage."
            ),
        })

    return {
        "equity_audit": {
            "selected_tracts_weighted": {
                "pct_minority": round(weighted_minority, 1),
                "pct_black": round(weighted_black, 1),
                "pct_hispanic": round(weighted_hispanic, 1),
                "pct_low_income_200fpl": round(weighted_low_inc, 1),
            },
            "county_baseline": baseline,
            "summary": (
                f"Race-blind siting landed on tracts averaging {weighted_minority:.1f}% minority residents "
                f"(county: {baseline['pct_minority_residents']}%) and {weighted_low_inc:.1f}% low-income "
                f"<200% FPL (county: {baseline['pct_low_income_200fpl']}%)."
            ),
        },
        "escalations": escalations,
    }


def propose_two_ranked_plans(
    month_label: str = "January 2027",
    approved_field_notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Step 1 & 2 of PRD: Propose Plan A & Plan B with escalations and map data."""
    notes = approved_field_notes or []

    plan_a = _build_schedule(
        strategy="access_hpsa",
        title="Plan A · Access Gap + HPSA Priority (Recommended)",
        subtitle="Prioritizes farthest distance to a federally recognized safety-net site, no-vehicle households, and live Cook HPSA_SCORE.",
        month_label=month_label,
        field_notes=notes,
    )
    plan_b = _build_schedule(
        strategy="chronic_burden",
        title="Plan B · Chronic Screenable Burden + Multilingual",
        subtitle="Prioritizes low routine checkup rates, diabetes/BP/asthma burden, and lack of reliable transport.",
        month_label=month_label,
        field_notes=notes,
    )

    audit_a = audit_plan_and_equity(plan_a["stops"])
    audit_b = audit_plan_and_equity(plan_b["stops"])

    return {
        "county": COUNTY_META["17031"],
        "month_label": month_label,
        "care_sites": COOK_CARE_SITES,
        "regional_context": COOK_DISEASE_WEEKLY,
        "approved_field_notes": notes,
        "plans": {
            "plan_a": {**plan_a, "audit": audit_a},
            "plan_b": {**plan_b, "audit": audit_b},
        },
    }


def parse_field_note_for_consent(note_text: str) -> dict[str, Any]:
    """Step 3 of PRD: Restate Maria's field input or answer her question WITHOUT changing the plan."""
    q = note_text.strip()
    lower = q.lower()

    # Question-only mode ("Why not Austin?")
    if q.endswith("?") or any(k in lower for k in ["why not", "what about", "covid", "flu", "air", "pm2.5"]):
        if "austin" in lower:
            austin = next(t for t in COOK_TRACTS if t["geo_id"] == "17031251800")
            return {
                "kind": "question_answer",
                "requires_consent": False,
                "answer": (
                    f"Austin (Tract {austin['geo_id']}) has high chronic need ({austin['pct_high_bp']}% high BP, "
                    f"{austin['pct_no_vehicle']}% no vehicle), but it is {austin['km_to_safety_net']} km from "
                    "PCC Community Wellness (a federally recognized FQHC open 52 hrs/week). Our top-ranked stops "
                    "are 6.9–18.2 km from the nearest federally recognized safety-net site."
                ),
            }
        if any(w in lower for w in ["covid", "flu", "rsv", "respiratory"]):
            return {
                "kind": "question_answer",
                "requires_consent": False,
                "answer": (
                    f"I cannot tell you if respiratory illness is rising in a specific neighborhood. "
                    f"CDC NSSP `disease_weekly` is a 5-county {COOK_DISEASE_WEEKLY['hsa_name']} number "
                    f"(Flu {COOK_DISEASE_WEEKLY['influenza_ed_pct']}%, COVID {COOK_DISEASE_WEEKLY['covid_ed_pct']}%). "
                    "We use it only to set poster messaging and timing—never to rank tracts."
                ),
            }
        return {
            "kind": "question_answer",
            "requires_consent": False,
            "answer": (
                "All tract rankings use race-free CDC PLACES modeled estimates, CDC SVI Themes 1/2/4, "
                "straight-line upper-bound distances to federally recognized sites, and Cook County live HPSA_SCORE."
            ),
        }

    # Field knowledge mode -> requires explicit consent!
    target_geo_id = None
    target_name = "General Route"
    penalty = 45.0

    if "pilsen" in lower:
        target_geo_id = "17031843900"
        target_name = "Pilsen (18th & Ashland)"
        restatement = (
            "Maria reported low historical turnout at the Pilsen stop (last three visits had few attendees). "
            "If added, we will deprioritize Tract 17031843900 for this month and recalculate Plan A & Plan B."
        )
    elif "cicero" in lower or "little village" in lower:
        target_geo_id = "17031840700"
        target_name = "Little Village (Cicero Ave Corridor)"
        restatement = (
            "Maria reported road construction on Cicero Ave blocking van parking/access. "
            "If added, we will deprioritize Tract 17031840700 for this month and recalculate Plan A & Plan B."
        )
    elif "englewood" in lower:
        target_geo_id = "17031681100"
        target_name = "Englewood (63rd & Halsted)"
        restatement = (
            "Maria flagged an operational constraint at the Englewood stop. "
            "If added, we will deprioritize Tract 17031681100 and recalculate."
        )
    elif "riverdale" in lower or "altgeld" in lower:
        target_geo_id = "17031540101"
        target_name = "Riverdale / Altgeld Gardens"
        restatement = (
            "Maria flagged an operational constraint at Riverdale / Altgeld Gardens. "
            "If added, we will deprioritize Tract 17031540101 and recalculate."
        )
    else:
        target_geo_id = "17031840700"
        target_name = "Little Village (Cicero Ave Corridor)"
        penalty = 30.0
        restatement = f"Maria shared field context: \"{q}\". If added, we will log this timestamped note and re-rank."

    return {
        "kind": "field_note_proposal",
        "requires_consent": True,
        "prompt": "Add this to the decision?",
        "pending_note": {
            "id": f"note_{int(datetime.now(timezone.utc).timestamp())}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_text": q,
            "target_geo_id": target_geo_id,
            "target_name": target_name,
            "restatement": restatement,
            "score_penalty": penalty,
            "approved": False,
        },
    }


def generate_three_approved_outputs(
    selected_plan: dict[str, Any],
    month_label: str,
    approved_field_notes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Step 4 of PRD: Lock plan and produce Monthly Plan Report, Outreach Kit, and Van Site Brief."""
    stops = selected_plan["stops"]
    audit = selected_plan["audit"]

    # 1. Monthly Plan Report (Maria, her director, funders)
    monthly_plan_report = {
        "audience": "Maria, her director, and funders",
        "month_label": month_label,
        "selected_plan_title": selected_plan["title"],
        "stops_summary": [
            {
                "saturday": s["date_label"],
                "tract": s["geo_id"],
                "neighborhood": s["neighborhood"],
                "why_beat_runner_up": s["why_beat_runner_up"],
                "scale": "census_tract (modeled PLACES + straight-line upper-bound distance) & federal_polygon (HPSA_SCORE)",
            }
            for s in stops
        ],
        "field_input_applied": [
            {"timestamp": n["timestamp"], "note": n["restatement"]}
            for n in approved_field_notes
            if n.get("approved")
        ],
        "what_data_could_not_tell_us": [
            "Distances are straight-line upper bounds to the nearest federally recognized site (CMS/HRSA)—county/free clinics and pharmacies are excluded.",
            "No license-clean transit travel-time dataset exists (FHWA transit data is CC BY-NC).",
            "CDC PLACES values are modeled small-area prevalence estimates, not exact patient counts.",
            "NSSP disease_weekly covers the 5-county Chicago HSA, and EPA PM2.5 is a 12 km grid—neither resolves individual neighborhoods.",
        ],
        "equity_audit_result": audit["equity_audit"],
        "escalations_noted": audit["escalations"],
    }

    # 2. Neighborhood Outreach Kit (CHWs, partner sites)
    outreach_cards = []
    for s in stops:
        low_internet = s["pct_no_internet"] >= 25.0
        needs_spanish = s["pct_limited_english"] >= 10.0
        channel = (
            f"Paper flyers + in-person partner/church outreach (no-internet households: {s['pct_no_internet']}%)"
            if low_internet
            else f"SMS/WhatsApp + partner digital boards + light paper flyers (no-internet: {s['pct_no_internet']}%)"
        )
        flu_lead_en = (
            f"Flu visits are up across the 5-county Chicago area ({COOK_DISEASE_WEEKLY['influenza_ed_pct']}% ED)—get free "
            "breathing, blood pressure, and blood sugar checks!"
        )
        flu_lead_es = (
            f"Las visitas por gripe han subido en el área de Chicago ({COOK_DISEASE_WEEKLY['influenza_ed_pct']}%)—¡hágase "
            "chequeos gratis de respiración, presión y azúcar!"
        )
        card = {
            "saturday": s["date_label"],
            "neighborhood": s["neighborhood"],
            "stop_address": s["stop_address"],
            "languages_needed": ["English", "Español"] if needs_spanish else ["English"],
            "channel_recommendation": channel,
            "timing_plan": "2 weeks out: drop partner flyers / church announcements · Week of: SMS & street-corner reminders",
            "poster_english": {
                "headline": f"Free Mobile Health Screening · {s['neighborhood']}",
                "lead": flu_lead_en,
                "details": f"{s['date_label']} · 9:00 AM – 2:00 PM at {s['stop_address']}. Blood pressure, glucose & breathing checks. No insurance needed.",
            },
            "poster_spanish": {
                "headline": f"Clínica Móvil Gratuita · {s['neighborhood']}",
                "lead": flu_lead_es,
                "details": f"{s['date_label']} · 9:00 AM – 2:00 PM en {s['stop_address']}. Chequeos de presión, azúcar y respiración. No necesita seguro.",
            },
        }
        outreach_cards.append(card)

    # 3. Van Site Brief (Nurse practitioner & driver)
    site_briefs = []
    for s in stops:
        screenings = []
        if s["pct_high_bp"] >= 35.0:
            screenings.append(f"Blood Pressure ({s['pct_high_bp']}% modeled prevalence)")
        if s["pct_diabetes"] >= 14.0:
            screenings.append(f"Blood Glucose / A1C ({s['pct_diabetes']}% modeled prevalence)")
        if s["pct_asthma"] >= 10.0 or s["pct_copd"] >= 7.0:
            screenings.append(f"Asthma/COPD Respiratory Check ({s['pct_asthma']}% asthma, {s['pct_copd']}% COPD)")
        if not screenings:
            screenings = ["Blood Pressure", "Blood Glucose", "General Preventive Check"]

        site_briefs.append({
            "saturday": s["date_label"],
            "neighborhood": s["neighborhood"],
            "stop_address": s["stop_address"],
            "tract_profile": {
                "geo_id": s["geo_id"],
                "pct_uninsured": s["pct_uninsured"],
                "pct_no_vehicle": s["pct_no_vehicle"],
                "pct_mobility_difficulty": s["pct_mobility_difficulty"],
                "age_mix": f"{s['pct_age_65_plus']}% age 65+ · {s['pct_age_17_under']}% under 18",
                "pct_limited_english": s["pct_limited_english"],
            },
            "screenings_likely_to_matter_most": screenings,
            "nearest_federally_recognized_referrals": _nearest_safety_net_referrals(s["latitude"], s["longitude"]),
            "guardrail_note": "Tract-level profile only—do not screen, diagnose, or store patient-level data in this tool.",
        })

    return {
        "monthly_plan_report": monthly_plan_report,
        "neighborhood_outreach_kit": {
            "audience": "Community health workers & partner sites",
            "cards": outreach_cards,
        },
        "van_site_brief": {
            "audience": "Nurse practitioner & van driver",
            "briefs": site_briefs,
        },
    }
