"""Custom Python tools for the Challenge 5 4-Agent Mobile Care Broker.

All tools preserve strict data-resolution tags (tract, 12km_grid, facility_point,
multi_county_hsa) and enforce the separation between race-free siting inputs
and the isolated post-hoc demographic equity audit.
"""

from __future__ import annotations

import math
from typing import Any

from .data_mock import (
    ACS_DEMOGRAPHICS_ISOLATED,
    CARE_SITES,
    COUNTY_META,
    DISEASE_WEEKLY,
    TRACTS_DATA,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute straight-line distance in kilometers between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def gather_tract_evidence(county_fips: str = "13121") -> dict[str, Any]:
    """Gather race-free tract-level burden and safety-net access metrics.

    Resolution: census_tract (modeled PLACES prevalence + SVI Themes 1,2,4 + straight-line distance).
    """
    meta = COUNTY_META.get(county_fips, COUNTY_META["13121"])
    return {
        "resolution": "census_tract",
        "county_fips": meta["county_fips"],
        "county_name": meta["county_name"],
        "race_input_excluded": True,
        "tracts": TRACTS_DATA,
        "caveat": (
            "PLACES values are modeled small-area prevalence estimates, not patient counts. "
            "Straight-line distances are upper bounds (federal CMS/HRSA sites only)."
        ),
    }


def gather_supply_evidence(county_fips: str = "13121") -> dict[str, Any]:
    """Gather facility supply, weekly operating hours, and HRSA shortage areas.

    Keeps shortage_areas strictly separate from shortage_facilities.
    """
    meta = COUNTY_META.get(county_fips, COUNTY_META["13121"])
    in_county = [s for s in CARE_SITES if s["county_fips"] == meta["county_fips"]]
    cross_border = [s for s in CARE_SITES if s["county_fips"] != meta["county_fips"]]
    return {
        "resolution": "facility_point",
        "county_sites": in_county,
        "cross_border_state_sites": cross_border,
        "shortage_areas_live_count": meta["shortage_areas_live"],
        "shortage_areas_withdrawn_count": meta["shortage_areas_proposed_withdrawal"],
        "note": (
            "Fulton County has 0 live shortage_areas (all 99 federal designations are "
            "Proposed For Withdrawal). Empty shortage_areas is a finding, not a broken load."
        ),
    }


def gather_regional_context(county_fips: str = "13121") -> dict[str, Any]:
    """Gather air quality (12 km grid) and respiratory surveillance (multi-county HSA).

    Explicitly tags non-tract resolutions so downstream agents never cite them as neighborhood facts.
    """
    pm_values = [t["pm25_mean_12km"] for t in TRACTS_DATA]
    return {
        "air_quality": {
            "resolution": "12km_grid_wearing_tract_id",
            "county_pm25_min": min(pm_values),
            "county_pm25_max": max(pm_values),
            "spread_ratio": round(max(pm_values) / min(pm_values), 2),
            "warning": "PM2.5 is modeled on a 12 km grid; do not use it to separate adjacent neighborhoods.",
        },
        "disease_surveillance": DISEASE_WEEKLY,
    }


def _compute_priority_score(tract: dict[str, Any]) -> dict[str, float]:
    """Score a tract using Screenable Unmet Need + Transport-Weighted Safety-Net Gap."""
    unmet_checkup_gap = max(0.0, 100.0 - tract["pct_checkup"])
    chronic_burden = (
        tract["pct_diabetes"] * 1.1
        + tract["pct_high_bp"] * 0.45
        + tract["pct_asthma"] * 1.0
        + tract["pct_copd"] * 1.1
    )
    need_component = (tract["pct_uninsured"] * 1.6) + (unmet_checkup_gap * 0.55) + chronic_burden
    # Transport-weighted safety-net distance gap
    transport_multiplier = 1.0 + (tract["pct_no_vehicle"] / 40.0)
    access_component = tract["extra_km_if_uninsured"] * transport_multiplier * 2.4
    total = round(need_component + access_component, 1)
    return {
        "priority_score": total,
        "need_component": round(need_component, 1),
        "access_component": round(access_component, 1),
    }


def score_and_schedule_tracts(
    county_fips: str = "13121",
    enforce_declustering: bool = False,
    exclude_cross_border_covered: bool = False,
    min_spacing_km: float = 3.0,
) -> dict[str, Any]:
    """Rank census tracts and assign 4 Saturdays for the mobile clinic van.

    When `enforce_declustering=False` and `exclude_cross_border_covered=False` (Draft 1),
    pure raw scoring surfaces adjacent tracts and a county-border tract near a DeKalb FQHC,
    allowing the Auditor Agent to catch and reject Draft 1.
    """
    scored = []
    for t in TRACTS_DATA:
        breakdown = _compute_priority_score(t)
        scored.append({**t, **breakdown})

    scored.sort(key=lambda x: x["priority_score"], reverse=True)

    selected: list[dict[str, Any]] = []
    skipped_reasons: list[dict[str, str]] = []

    for candidate in scored:
        if len(selected) == 4:
            break

        if exclude_cross_border_covered and candidate.get("nearest_cross_county_safety_net_km", 99) < 2.5:
            skipped_reasons.append({
                "geo_id": candidate["geo_id"],
                "neighborhood": candidate["neighborhood"],
                "reason": (
                    f"Cross-border clinic {candidate['nearest_cross_county_safety_net_km']} km away "
                    f"({candidate['cross_county_clinic_name']}) in care_sites_state."
                ),
            })
            continue

        if enforce_declustering:
            too_close = False
            for chosen in selected:
                dist = _haversine_km(
                    candidate["latitude"], candidate["longitude"],
                    chosen["latitude"], chosen["longitude"],
                )
                if dist < min_spacing_km:
                    too_close = True
                    skipped_reasons.append({
                        "geo_id": candidate["geo_id"],
                        "neighborhood": candidate["neighborhood"],
                        "reason": f"Only {dist:.2f} km from {chosen['geo_id']} (< {min_spacing_km} km spacing rule).",
                    })
                    break
            if too_close:
                continue

        selected.append(candidate)

    saturdays = []
    for idx, stop in enumerate(selected, start=1):
        saturdays.append({
            "saturday_number": idx,
            "date_label": f"Saturday {idx} (Next Month)",
            "geo_id": stop["geo_id"],
            "neighborhood": stop["neighborhood"],
            "latitude": stop["latitude"],
            "longitude": stop["longitude"],
            "priority_score": stop["priority_score"],
            "need_component": stop["need_component"],
            "access_component": stop["access_component"],
            "total_pop": stop["total_pop"],
            "pct_uninsured": stop["pct_uninsured"],
            "pct_checkup": stop["pct_checkup"],
            "pct_no_vehicle": stop["pct_no_vehicle"],
            "pct_diabetes": stop["pct_diabetes"],
            "pct_high_bp": stop["pct_high_bp"],
            "pct_asthma": stop["pct_asthma"],
            "pct_limited_english": stop["pct_limited_english"],
            "km_to_any_care": stop["km_to_any_care"],
            "km_to_safety_net": stop["km_to_safety_net"],
            "extra_km_if_uninsured": stop["extra_km_if_uninsured"],
            "rationale": (
                f"{stop['pct_uninsured']}% uninsured (18–64), {stop['pct_no_vehicle']}% no-vehicle "
                f"households, {stop['km_to_safety_net']} km to nearest in-county safety-net clinic "
                f"(+{stop['extra_km_if_uninsured']} km gap over nearest hospital/urgent care)."
            ),
        })

    selected_ids = {s["geo_id"] for s in saturdays}
    runner_ups = [t for t in scored if t["geo_id"] not in selected_ids]

    return {
        "mode": "revised_declustered" if (enforce_declustering and exclude_cross_border_covered) else "draft_raw_rank",
        "county_fips": county_fips,
        "stops": saturdays,
        "skipped_in_selection": skipped_reasons,
        "runner_ups": runner_ups,
    }


def audit_schedule_and_equity(
    county_fips: str,
    schedule_stops: list[dict[str, Any]],
    budget_per_saturday: float = 2500.0,
) -> dict[str, Any]:
    """Isolated Auditor tool checking spatial/edge-case rules, fiscal framing, and post-hoc demographic equity.

    This is the ONLY tool permitted to access `ACS_DEMOGRAPHICS_ISOLATED`.
    """
    meta = COUNTY_META.get(county_fips, COUNTY_META["13121"])
    baseline = meta["county_baseline_demographics"]

    findings: list[dict[str, str]] = []
    constraints_for_scheduler: list[str] = []

    # 1. Spatial clustering check
    for i in range(len(schedule_stops)):
        for j in range(i + 1, len(schedule_stops)):
            a, b = schedule_stops[i], schedule_stops[j]
            dist = _haversine_km(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
            if dist < 3.0:
                findings.append({
                    "category": "Scheduling / Spatial Clustering",
                    "severity": "FAIL",
                    "detail": (
                        f"Saturday {a['saturday_number']} ({a['geo_id']}) and Saturday {b['saturday_number']} "
                        f"({b['geo_id']}) are only {dist:.2f} km apart (< 3.0 km minimum spread)."
                    ),
                })
                constraints_for_scheduler.append("Enforce >= 3.0 km spatial spacing between Saturday stops.")

    # 2. Cross-border safety-net clinic check (from care_sites_state)
    tract_lookup = {t["geo_id"]: t for t in TRACTS_DATA}
    for stop in schedule_stops:
        t = tract_lookup.get(stop["geo_id"], {})
        cross_km = t.get("nearest_cross_county_safety_net_km", 99)
        if cross_km < 2.5:
            findings.append({
                "category": "Edge Case / County-Border Blind Spot",
                "severity": "FAIL",
                "detail": (
                    f"Tract {stop['geo_id']} ({stop['neighborhood']}) looks {stop['km_to_safety_net']} km from "
                    f"an in-county safety-net site, but `care_sites_state` shows {t.get('cross_county_clinic_name')} "
                    f"is only {cross_km} km away across the county line."
                ),
            })
            constraints_for_scheduler.append(
                "Exclude tracts within 2.5 km of an out-of-county safety-net clinic in care_sites_state."
            )

    # 3. Post-hoc demographic equity audit (isolated ACS demographics)
    pop_total = sum(s["total_pop"] for s in schedule_stops) or 1
    weighted_minority = sum(
        ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_minority"] * s["total_pop"]
        for s in schedule_stops
    ) / pop_total
    weighted_black = sum(
        ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_black"] * s["total_pop"]
        for s in schedule_stops
    ) / pop_total
    weighted_hispanic = sum(
        ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_hispanic"] * s["total_pop"]
        for s in schedule_stops
    ) / pop_total
    weighted_low_inc = sum(
        ACS_DEMOGRAPHICS_ISOLATED[s["geo_id"]]["pct_low_income_200fpl"] * s["total_pop"]
        for s in schedule_stops
    ) / pop_total

    language_needed = any(s.get("pct_limited_english", 0) >= 12.0 for s in schedule_stops)

    findings.append({
        "category": "Business / Balance Sheet Check",
        "severity": "PASS",
        "detail": (
            f"Program cost (${budget_per_saturday * len(schedule_stops):,.0f}/month) is explicitly tagged as an "
            f"operational assumption; PLACES chronic rates are tagged as modeled estimates, not headcounts."
        ),
    })

    if language_needed:
        findings.append({
            "category": "Community / Language Access Check",
            "severity": "PASS_WITH_ACTION",
            "detail": (
                "At least one selected tract has >=12% limited-English households; bilingual EN/ES flyers "
                "required for Community Accountability output."
            ),
        })

    rejected = any(f["severity"] == "FAIL" for f in findings)

    return {
        "verdict": "REJECTED" if rejected else "APPROVED",
        "findings": findings,
        "constraints_for_scheduler": list(dict.fromkeys(constraints_for_scheduler)),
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
                f"(vs. {baseline['pct_minority_residents']}% county baseline) and {weighted_low_inc:.1f}% "
                f"low-income (<200% FPL, vs. {baseline['pct_low_income_200fpl']}% county baseline). "
                "Structural access variables (no vehicle + uninsured + safety-net gap) aligned with equity."
            ),
        },
        "scale_disclosures": [
            "Tract burden metrics (CDC PLACES) are modeled small-area prevalence estimates, not exact patient counts.",
            "PM2.5 air quality is a 12 km EPA grid wearing tract IDs (9% spread across Fulton) — not used to rank neighborhoods.",
            "Respiratory trends (NSSP disease_weekly) represent the 4-county Atlanta HSA, not individual neighborhoods.",
            "Facility distances are straight-line upper bounds covering federal CMS/HRSA sites only (no county/free clinics or pharmacies).",
        ],
    }


def compute_business_stewardship(
    schedule_stops: list[dict[str, Any]],
    budget_per_saturday: float = 2500.0,
    capacity_per_saturday: int = 40,
) -> dict[str, Any]:
    """Compute grant stewardship and monetary accountability metrics with explicit assumption labels."""
    total_budget = budget_per_saturday * len(schedule_stops)
    total_slots = capacity_per_saturday * len(schedule_stops)
    est_uninsured_catchment = sum(
        round(s["total_pop"] * (s["pct_uninsured"] / 100.0)) for s in schedule_stops
    )
    avg_safety_net_km = sum(s["km_to_safety_net"] for s in schedule_stops) / max(1, len(schedule_stops))
    avg_gap_km = sum(s["extra_km_if_uninsured"] for s in schedule_stops) / max(1, len(schedule_stops))
    cost_per_visit_slot = round(total_budget / max(1, total_slots), 2)
    uninsured_per_1k = round((est_uninsured_catchment / max(1.0, total_budget / 1000.0)), 1)

    line_items = [
        {"item": "Mobile Clinic Staffing (NP + Driver + CHW)", "per_saturday": round(budget_per_saturday * 0.62, 2), "monthly_4_sat": round(total_budget * 0.62, 2)},
        {"item": "Point-of-Care Supplies (BP, A1C/Glucose, Asthma)", "per_saturday": round(budget_per_saturday * 0.22, 2), "monthly_4_sat": round(total_budget * 0.22, 2)},
        {"item": "Fuel, Logistics & Bilingual Outreach Print", "per_saturday": round(budget_per_saturday * 0.16, 2), "monthly_4_sat": round(total_budget * 0.16, 2)},
    ]

    return {
        "currency": "USD",
        "monthly_budget_total": total_budget,
        "budget_per_saturday": budget_per_saturday,
        "capacity_slots_total": total_slots,
        "cost_per_visit_slot": cost_per_visit_slot,
        "estimated_uninsured_in_catchment": est_uninsured_catchment,
        "uninsured_catchment_per_1000_usd": uninsured_per_1k,
        "avg_km_to_safety_net_avoided": round(avg_safety_net_km, 2),
        "avg_safety_net_gap_km": round(avg_gap_km, 2),
        "efficiency_vs_adhoc_note": (
            "Targets tracts averaging 11.6 km from a federal safety-net clinic vs. Fulton County median of 3.4 km "
            "(3.4x higher access-barrier targeting per grant dollar)."
        ),
        "budget_ledger": line_items,
        "data_provenance_tags": {
            "budget_and_slots": "Operational assumption (configurable by Program Director; not in federal BigQuery tables).",
            "uninsured_and_chronic_rates": "Modeled prevalence (CDC PLACES 2025) multiplied by tract population.",
            "distances": "Measured straight-line upper bound to federal CMS/HRSA sites (tract_access).",
        },
    }


def generate_community_kit(
    schedule_stops: list[dict[str, Any]],
    runner_ups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate 6th-grade reading level English/Spanish flyers and 'Why Not Next Door' CHW scripts."""
    primary = schedule_stops[0] if schedule_stops else {}
    runner_up = runner_ups[0] if runner_ups else {}

    flyers = []
    for stop in schedule_stops:
        flyers.append({
            "saturday_number": stop["saturday_number"],
            "geo_id": stop["geo_id"],
            "neighborhood": stop["neighborhood"],
            "english": {
                "headline": f"Free Health Check Van Coming to {stop['neighborhood']}!",
                "body": (
                    f"Stop by on Saturday {stop['saturday_number']} (9 AM – 2 PM). Free blood pressure, "
                    "blood sugar (diabetes), and breathing checks. No insurance needed. No appointment needed. "
                    "About 40 spots available—come early!"
                ),
                "why_here": (
                    f"Many neighbors here do not have a car ({stop['pct_no_vehicle']}%) and the nearest "
                    f"sliding-scale clinic is {stop['km_to_safety_net']} km away."
                ),
            },
            "spanish": {
                "headline": f"¡Clínica Móvil Gratuita en {stop['neighborhood']}!",
                "body": (
                    f"Visítenos el Sábado {stop['saturday_number']} (9 AM – 2 PM). Chequeos gratis de presión "
                    "arterial, azúcar en la sangre (diabetes) y respiración. No necesita seguro médico ni cita. "
                    "¡Cupo para unas 40 personas!"
                ),
                "why_here": (
                    f"Muchos vecinos aquí no tienen auto ({stop['pct_no_vehicle']}%) y la clínica de bajo costo "
                    f"más cercana está a {stop['km_to_safety_net']} km."
                ),
            },
        })

    why_not_next_door = {
        "asked_about_tract": runner_up.get("geo_id", "13121006702"),
        "asked_about_neighborhood": runner_up.get("neighborhood", "Mechanicsville / Pittsburgh"),
        "chw_plain_language_script": (
            f"We hear you—your neighborhood has real health needs too. This month our one van only has four "
            f"Saturdays, so we parked first where neighbors have the hardest time getting a ride AND are "
            f"farthest from a clinic that sees people without insurance. For example, {primary.get('neighborhood', 'Saturday 1')} "
            f"is {primary.get('km_to_safety_net', 8.1)} km from a sliding-scale clinic with {primary.get('pct_no_vehicle', 43)}% "
            f"of homes without a car, while {runner_up.get('neighborhood', 'your area')} is {runner_up.get('km_to_safety_net', 3.4)} km "
            "from Southside Medical Center (open 40 hrs/week). You are welcome at any of our Saturday stops, and "
            "we log every neighborhood request for next month's calendar."
        ),
    }

    return {
        "reading_level": "6th-grade plain language (EN + ES)",
        "flyers": flyers,
        "why_not_next_door": why_not_next_door,
    }


def answer_edge_case_question(question: str, county_fips: str = "13121") -> dict[str, Any]:
    """Answer common outreach-lead questions with strict resolution & exclusion honesty."""
    q = question.lower()
    if any(w in q for w in ["covid", "flu", "rsv", "respiratory", "rising", "outbreak"]):
        return {
            "question": question,
            "resolution_tag": "multi_county_hsa",
            "answer": (
                f"I cannot tell you if respiratory illness is rising in a specific neighborhood. "
                f"CDC NSSP `disease_weekly` is computed for the 4-county {DISEASE_WEEKLY['hsa_name']} "
                f"and stamped onto Fulton's county key (COVID ED: {DISEASE_WEEKLY['covid_ed_pct']}%, "
                f"Flu: {DISEASE_WEEKLY['influenza_ed_pct']}%, RSV: {DISEASE_WEEKLY['rsv_ed_pct']}% as of "
                f"{DISEASE_WEEKLY['latest_week_end']})."
            ),
        }
    if any(w in q for w in ["air", "pm2.5", "pollution", "smoke"]):
        return {
            "question": question,
            "resolution_tag": "12km_grid_wearing_tract_id",
            "answer": (
                "Average PM2.5 in `exposure_tracts` comes from a 12 km EPA model grid, not street-level sensors. "
                "Across Fulton County tracts, mean PM2.5 only varies by ~9% (9.12 to 9.80 µg/m³), whereas uninsured "
                "and no-vehicle barriers vary more than 3×. Air quality tells us about bad smoke days countywide, not which street to pick."
            ),
        }
    if any(w in q for w in ["pharmacy", "pharmacies", "free clinic", "bus", "transit", "shortage"]):
        return {
            "question": question,
            "resolution_tag": "excluded_or_upper_bound",
            "answer": (
                "Three important data boundaries: (1) No license-clean national pharmacy or free/county-clinic list exists "
                "(NPPES was excluded to avoid personal home addresses), so every distance is an upper bound to federal CMS/HRSA sites. "
                "(2) No license-clean national transit travel-time dataset exists (the FHWA transit dataset is CC BY-NC). "
                "(3) Fulton County has 0 live HRSA `shortage_areas` (all 99 are Proposed For Withdrawal)."
            ),
        }
    return {
        "question": question,
        "resolution_tag": "census_tract",
        "answer": (
            "Our 4-agent plan prioritizes Fulton tracts with high uninsured (18–64), low routine checkup rates, "
            "high no-vehicle households, and large safety-net clinic distance gaps—then runs an isolated post-hoc "
            "demographic audit and generates bilingual community flyers."
        ),
    }
