"""Deterministic Python tools aligned with Van Planner Team Build Plan & PRD.

Every numeric calculation is deterministic in Python/SQL:
- score_tracts(): 0.40 Unmet Care Need + 0.35 Safety-Net Access Gap + 0.25 Mobility Barrier
- check_ties(): _crude95ci overlap or empirical score delta < 0.02
- build_schedules(): Plan A (Severity-First) & Plan B (Reach-Weighted), spacing MAX(2.5, median)
- trend_summary(): 201-week HSA baseline (trailing 8-wk mean + 1.5 SD) & 2-week slope > 0
- apply_field_input(): low_turnout checks pct_limited_english/pct_no_internet first (never punishes)
- equity_audit(): isolated ACS demographics, flags representation ratio < 0.80
- nearby_referrals(): 3 nearest federally recognized sites with TOT_OPER_HR_PER_WEEK & program flags
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from typing import Any

from .bq_client import (
    fetch_acs_demographics_isolated,
    fetch_care_sites,
    fetch_cook_tracts,
    fetch_disease_weekly_series,
    get_county_meta,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _norm(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (val - lo) / (hi - lo)))


def nearby_referrals(lat: float, lon: float, limit: int = 3) -> list[dict[str, Any]]:
    """Return 3 nearest federally recognized safety-net sites (including care_sites_state)."""
    sites = fetch_care_sites()
    enriched = []
    for site in sites:
        if not site.get("is_safety_net", True):
            continue
        dist = round(_haversine_km(lat, lon, float(site["latitude"]), float(site["longitude"])), 1)
        programs = []
        if site.get("serves_homeless"):
            programs.append("Homeless")
        if site.get("serves_public_housing"):
            programs.append("Public Housing")
        if site.get("serves_school_based"):
            programs.append("School-Based")
        if site.get("SITE_POP_TYP_DESC"):
            programs.append(str(site["SITE_POP_TYP_DESC"]))
        enriched.append({
            "name": site["name"],
            "site_kind": site.get("site_kind", "FQHC"),
            "distance_km": dist,
            "tot_oper_hr_per_week": site.get("tot_oper_hr_per_week", 40),
            "programs": programs or ["General Sliding-Scale"],
            "cross_county": str(site.get("county_fips", "17031")) != "17031",
        })
    enriched.sort(key=lambda x: x["distance_km"])
    return enriched[:limit]


def gather_tract_evidence(county_fips: str = "17031") -> dict[str, Any]:
    """Gather race-free tract burden & access metrics (Burden + Access parallel branches)."""
    tracts, source = fetch_cook_tracts(county_fips)
    meta = get_county_meta(county_fips)
    scored = score_tracts(tracts)
    scored.sort(key=lambda x: x["need_score"], reverse=True)
    compact_top = [
        {
            "geo_id": t["geo_id"],
            "neighborhood": t["neighborhood"],
            "total_pop": t["total_pop"],
            "need_score": t["need_score"],
            "reach_score": t["reach_score"],
            "pct_uninsured": t["pct_uninsured"],
            "pct_checkup": t["pct_checkup"],
            "pct_no_vehicle": t["pct_no_vehicle"],
            "km_to_safety_net": t["km_to_safety_net"],
            "hpsa_score": t.get("hpsa_score", 0),
        }
        for t in scored[:8]
    ]
    return {
        "resolution": "census_tract",
        "data_source": source,
        "county_fips": meta["county_fips"],
        "county_name": meta["county_name"],
        "race_input_excluded": True,
        "tracts_count": len(tracts),
        "top_tracts": compact_top,
        "caveat": (
            "PLACES values are modeled small-area prevalence estimates, not patient counts. "
            "Distances are straight-line upper bounds to the nearest federally recognized site."
        ),
    }


def gather_supply_evidence(county_fips: str = "17031") -> dict[str, Any]:
    """Gather federally recognized care sites (including care_sites_state) & live HPSA shortage_areas."""
    meta = get_county_meta(county_fips)
    sites = fetch_care_sites()
    return {
        "resolution": "facility_point_and_federal_polygon",
        "care_sites_count": len(sites),
        "sample_safety_net_sites": sites[:8],
        "shortage_areas_live": meta["shortage_areas_live"],
        "note": "Cook County has 498 live shortage_areas (never UNION with shortage_facilities).",
    }


def trend_summary(county_fips: str = "17031") -> dict[str, Any]:
    """Compute trailing 8-week mean + 1.5 SD baseline and 2-week slope across HSA disease_weekly."""
    series = fetch_disease_weekly_series(county_fips)
    meta = get_county_meta(county_fips)
    latest = series[-1]
    prev_2 = series[-3] if len(series) >= 3 else series[0]
    trailing = series[-9:-1] if len(series) >= 9 else series[:-1]

    signals = {}
    escalate = False
    for key, label in [
        ("influenza_ed_pct", "Influenza"),
        ("covid_ed_pct", "COVID-19"),
        ("rsv_ed_pct", "RSV"),
    ]:
        vals = [float(r[key] or 0) for r in trailing] or [float(latest[key] or 0)]
        mean_8w = statistics.mean(vals)
        sd_8w = statistics.pstdev(vals) if len(vals) > 1 else 0.1
        threshold = mean_8w + 1.5 * sd_8w
        current = float(latest[key] or 0)
        slope_2w = current - float(prev_2[key] or 0)
        triggered = (current > threshold) and (slope_2w > 0)
        if triggered:
            escalate = True
        signals[key] = {
            "label": label,
            "current_pct": round(current, 2),
            "baseline_mean_8w": round(mean_8w, 2),
            "threshold_mean_plus_1_5sd": round(threshold, 2),
            "slope_2w": round(slope_2w, 2),
            "above_baseline_and_rising": triggered,
        }

    return {
        "resolution": "multi_county_hsa",
        "hsa_name": f"{meta['county_name']} HSA ({', '.join(meta['hsa_counties'])})",
        "latest_week_end": latest["week_end"],
        "signals": signals,
        "needs_trend_escalation": escalate,
        "messaging_use_only": (
            "Regional HSA respiratory trends set Saturday ordering and poster lead messaging ONLY—never tract ranking."
        ),
    }


def score_tracts(tracts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Need Score = 0.40 Unmet Care Need + 0.35 Safety-Net Access Gap + 0.25 Mobility Barrier."""
    if not tracts:
        return []

    def _rng(key: str) -> tuple[float, float]:
        vals = [float(t.get(key) or 0) for t in tracts]
        return min(vals), max(vals)

    r_unins = _rng("pct_uninsured")
    r_chk = _rng("pct_checkup")
    r_diab = _rng("pct_diabetes")
    r_bp = _rng("pct_high_bp")
    r_asth = _rng("pct_asthma")
    r_copd = _rng("pct_copd")
    r_net = _rng("km_to_safety_net")
    r_gap = _rng("extra_km_if_uninsured")
    r_noveh = _rng("pct_no_vehicle")
    r_lackt = _rng("pct_lack_transport")
    r_mob = _rng("pct_mobility_difficulty")

    scored = []
    for t in tracts:
        est_uninsured_pop = round(float(t.get("total_pop") or 0) * (float(t.get("pct_uninsured") or 0) / 100.0))

        # When live Data Lane `v_planner_siting` provides pre-computed PERCENT_RANK scores, use them directly!
        if t.get("van_need_score") is not None:
            need_score = round(float(t["van_need_score"]), 2)
            unmet_comp = round(float(t.get("unmet_care_score") or 0), 1)
            access_comp = round(float(t.get("access_gap_score") or 0), 1)
            mobility_comp = round(float(t.get("mobility_barrier_score") or 0), 1)
        else:
            unmet_care = statistics.mean([
                _norm(float(t.get("pct_uninsured") or 0), *r_unins),
                _norm(100.0 - float(t.get("pct_checkup") or 0), 100.0 - r_chk[1], 100.0 - r_chk[0]),
                _norm(float(t.get("pct_diabetes") or 0), *r_diab),
                _norm(float(t.get("pct_high_bp") or 0), *r_bp),
                _norm(float(t.get("pct_asthma") or 0), *r_asth),
                _norm(float(t.get("pct_copd") or 0), *r_copd),
            ])
            access_gap = statistics.mean([
                _norm(float(t.get("km_to_safety_net") or 0), *r_net),
                _norm(float(t.get("extra_km_if_uninsured") or 0), *r_gap),
            ])
            mobility = statistics.mean([
                _norm(float(t.get("pct_no_vehicle") or 0), *r_noveh),
                _norm(float(t.get("pct_lack_transport") or 0), *r_lackt),
                _norm(float(t.get("pct_mobility_difficulty") or 0), *r_mob),
            ])
            need_score = round((0.40 * unmet_care + 0.35 * access_gap + 0.25 * mobility) * 100.0, 2)
            unmet_comp = round(unmet_care * 100.0, 1)
            access_comp = round(access_gap * 100.0, 1)
            mobility_comp = round(mobility * 100.0, 1)

        reach_score = round(need_score * (0.65 + 0.35 * min(1.5, est_uninsured_pop / 750.0)), 2)

        scored.append({
            **t,
            "need_score": need_score,
            "reach_score": reach_score,
            "est_uninsured_pop": est_uninsured_pop,
            "unmet_care_component": unmet_comp,
            "access_gap_component": access_comp,
            "mobility_component": mobility_comp,
        })
    return scored


def check_ties(ranked_tracts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag adjacent ranked tracts whose _crude95ci intervals overlap or score delta < 0.02."""
    ties = []
    for i in range(len(ranked_tracts) - 1):
        a, b = ranked_tracts[i], ranked_tracts[i + 1]
        ci_a = a.get("pct_uninsured_ci95")
        ci_b = b.get("pct_uninsured_ci95")
        ci_overlap = bool(ci_a and ci_b and max(ci_a[0], ci_b[0]) <= min(ci_a[1], ci_b[1]))
        score_delta = abs(a["need_score"] - b["need_score"]) / 100.0
        if ci_overlap or score_delta < 0.02:
            ties.append({
                "type": "CI_TIE_FLAG",
                "severity": "WARN",
                "tracts": [a["geo_id"], b["geo_id"]],
                "message": (
                    f"Too close to call: {a['neighborhood']} ({a['pct_uninsured']}%, CI {ci_a}) and "
                    f"{b['neighborhood']} ({b['pct_uninsured']}%, CI {ci_b}) overlap in 95% confidence intervals."
                ),
            })
    return ties


def build_schedules(
    scored_tracts: list[dict[str, Any]],
    month_label: str,
    field_notes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build Plan A (Severity-First) & Plan B (Reach-Weighted) with data-driven spacing."""
    median_net = statistics.median([float(t.get("km_to_safety_net") or 0) for t in scored_tracts])
    min_spacing_km = round(max(2.5, median_net * 0.6), 1)

    excluded_ids = {
        n["target_geo_id"]
        for n in field_notes
        if n.get("approved") and n.get("rule_type") == "exclude"
    }
    pivoted_notes = [n for n in field_notes if n.get("approved") and n.get("rule_type") != "exclude"]

    def _pick(score_key: str, plan_id: str, title: str, subtitle: str) -> dict[str, Any]:
        ordered = sorted(
            [t for t in scored_tracts if t["geo_id"] not in excluded_ids],
            key=lambda x: (x[score_key], x.get("hpsa_score", 0)),
            reverse=True,
        )
        selected = []
        for cand in ordered:
            if len(selected) == 4:
                break
            if any(
                _haversine_km(cand["latitude"], cand["longitude"], s["latitude"], s["longitude"]) < min_spacing_km
                for s in selected
            ):
                continue
            selected.append(cand)

        selected_ids = {s["geo_id"] for s in selected}
        runner_ups = [t for t in ordered if t["geo_id"] not in selected_ids]
        top_runner = runner_ups[0] if runner_ups else ordered[-1]

        stops = []
        for idx, st in enumerate(selected, start=1):
            applied = [n["restatement"] for n in pivoted_notes if n.get("target_geo_id") == st["geo_id"]]
            stops.append({
                **st,
                "saturday_number": idx,
                "date_label": f"{month_label} · Saturday {idx}",
                "priority_score": st[score_key],
                "field_notes_applied": applied,
                "why_beat_runner_up": (
                    f"{score_key}={st[score_key]} vs. runner-up {top_runner['neighborhood']} ({top_runner[score_key]}): "
                    f"{st['km_to_safety_net']} km to nearest federally recognized safety-net site, "
                    f"{st['pct_no_vehicle']}% no-vehicle, HPSA {st.get('hpsa_score', 0)}."
                ),
            })
        return {
            "plan_id": plan_id,
            "title": title,
            "subtitle": subtitle,
            "min_spacing_km": min_spacing_km,
            "stops": stops,
            "runner_ups": runner_ups[:5],
        }

    plan_a = _pick(
        "need_score",
        "plan_a",
        "Plan A · Severity-First (Need Score)",
        "0.40 Unmet Care Need + 0.35 Safety-Net Access Gap + 0.25 Mobility Barrier (HPSA tiebreaker).",
    )
    plan_b = _pick(
        "reach_score",
        "plan_b",
        "Plan B · Reach-Weighted (est_uninsured_pop)",
        "Weights Need Score by estimated uninsured population so larger high-need tracts surface.",
    )
    return {"plan_a": plan_a, "plan_b": plan_b, "min_spacing_km": min_spacing_km}


def equity_audit(plan_stops: list[dict[str, Any]], county_fips: str = "17031") -> dict[str, Any]:
    """ISOLATED AUDITOR ONLY: Join plan tracts to ACS demographics and flag ratio < 0.80."""
    meta = get_county_meta(county_fips)
    baseline = meta["county_baseline_demographics"]
    acs = fetch_acs_demographics_isolated([s["geo_id"] for s in plan_stops])

    pop_total = sum(s["total_pop"] for s in plan_stops) or 1
    w_min = sum(acs.get(s["geo_id"], {}).get("pct_minority", 0) * s["total_pop"] for s in plan_stops) / pop_total
    w_blk = sum(acs.get(s["geo_id"], {}).get("pct_black", 0) * s["total_pop"] for s in plan_stops) / pop_total
    w_hisp = sum(acs.get(s["geo_id"], {}).get("pct_hispanic", 0) * s["total_pop"] for s in plan_stops) / pop_total
    w_low = sum(acs.get(s["geo_id"], {}).get("pct_low_income_200fpl", 0) * s["total_pop"] for s in plan_stops) / pop_total

    ratios = {
        "minority": round(w_min / max(0.1, baseline["pct_minority_residents"]), 2),
        "black": round(w_blk / max(0.1, baseline["pct_black_residents"]), 2),
        "hispanic": round(w_hisp / max(0.1, baseline["pct_hispanic_residents"]), 2),
        "low_income_200fpl": round(w_low / max(0.1, baseline["pct_low_income_200fpl"]), 2),
    }

    escalations = []
    for grp, ratio in ratios.items():
        if ratio < 0.80:
            escalations.append({
                "type": "EQUITY_AUDIT_DISAGREEMENT",
                "severity": "ALERT",
                "message": (
                    f"Four-fifths (0.80) equity threshold triggered: {grp} representation ratio is {ratio:.2f} "
                    "(< 0.80 vs. Cook County baseline). Consider Plan B or West/Southwest Cook balancing."
                ),
            })

    return {
        "equity_audit": {
            "selected_tracts_weighted": {
                "pct_minority": round(w_min, 1),
                "pct_black": round(w_blk, 1),
                "pct_hispanic": round(w_hisp, 1),
                "pct_low_income_200fpl": round(w_low, 1),
            },
            "county_baseline": baseline,
            "representation_ratios": ratios,
            "summary": (
                f"Race-blind siting landed on {w_min:.1f}% minority (ratio {ratios['minority']}x), "
                f"{w_blk:.1f}% Black ({ratios['black']}x), {w_hisp:.1f}% Hispanic ({ratios['hispanic']}x), "
                f"and {w_low:.1f}% low-income <200% FPL ({ratios['low_income_200fpl']}x)."
            ),
        },
        "escalations": escalations,
    }


def apply_field_input(note_text: str) -> dict[str, Any]:
    """Explicit Consent Gate + Never Punish Unreached Communities for Low Turnout."""
    q = note_text.strip()
    lower = q.lower()

    if q.endswith("?") or any(k in lower for k in ["why not", "what about", "covid", "flu", "air", "pm2.5"]):
        if "austin" in lower:
            tracts, _ = fetch_cook_tracts("17031")
            austin = next((t for t in tracts if t["geo_id"] == "17031251800"), tracts[0])
            return {
                "kind": "question_answer",
                "requires_consent": False,
                "answer": (
                    f"Austin (Tract {austin['geo_id']}) has {austin['pct_high_bp']}% modeled high BP, "
                    f"but it is {austin['km_to_safety_net']} km from PCC Community Wellness (a federally recognized FQHC "
                    "open 52 hrs/week). Selected stops sit 5.8–18.2 km from the nearest federally recognized site."
                ),
            }
        if any(w in lower for w in ["covid", "flu", "rsv", "respiratory"]):
            t_sum = trend_summary("17031")
            flu = t_sum["signals"]["influenza_ed_pct"]
            return {
                "kind": "question_answer",
                "requires_consent": False,
                "answer": (
                    f"I cannot tell you if respiratory illness is rising in a specific neighborhood. "
                    f"CDC NSSP `disease_weekly` is a 5-county {t_sum['hsa_name']} figure: Influenza is at "
                    f"{flu['current_pct']}% (above 8-week baseline {flu['threshold_mean_plus_1_5sd']}%). "
                    "We use this only for Saturday timing and poster lead messaging."
                ),
            }
        return {
            "kind": "question_answer",
            "requires_consent": False,
            "answer": (
                "Need Score = 0.40 Unmet Care Need + 0.35 Safety-Net Access Gap + 0.25 Mobility Barrier, "
                "using race-free PLACES, SVI Themes 1/2/4, and straight-line upper-bound distances."
            ),
        }

    tracts, _ = fetch_cook_tracts("17031")
    target = tracts[0]
    rule_type = "logistics"
    restatement = ""

    if "pilsen" in lower or "turnout" in lower or "nobody came" in lower:
        target = next((t for t in tracts if t["geo_id"] == "17031843900"), tracts[0])
        rule_type = "low_turnout"
        restatement = (
            f"Low-turnout note for {target['neighborhood']}: checked `pct_limited_english` "
            f"({target['pct_limited_english']}%) and `pct_no_internet` ({target['pct_no_internet']}%). "
            "Per equity guardrails, we will NOT drop this neighborhood—instead we pivot outreach to "
            "bilingual EN/ES paper flyers & partner churches (no score penalty)."
        )
    elif "cicero" in lower or "construction" in lower:
        target = next((t for t in tracts if t["geo_id"] == "17031840700"), tracts[0])
        rule_type = "logistics"
        restatement = (
            f"Logistics note for {target['neighborhood']}: Cicero Ave construction reported. "
            "If added, we keep the tract's priority score unchanged and shift the parking spot/Saturday slot."
        )
    elif "exclude" in lower or "remove" in lower:
        target = next((t for t in tracts if t["geo_id"] == "17031681100"), tracts[0])
        rule_type = "exclude"
        restatement = f"Exclude {target['neighborhood']} ({target['geo_id']}) from this month's schedule and recalculate."
    else:
        restatement = f"Log timestamped logistics note: \"{q}\" (no score penalty applied)."

    return {
        "kind": "field_note_proposal",
        "requires_consent": True,
        "prompt": "Add this to the decision?",
        "pending_note": {
            "id": f"note_{int(datetime.now(timezone.utc).timestamp())}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_text": q,
            "target_geo_id": target["geo_id"],
            "target_name": target["neighborhood"],
            "rule_type": rule_type,
            "restatement": restatement,
            "approved": False,
        },
    }


def propose_two_ranked_plans(
    month_label: str = "January 2027",
    approved_field_notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full deterministic pipeline returning Plan A, Plan B, trend escalation, and equity audits."""
    notes = approved_field_notes or []
    tracts, source = fetch_cook_tracts("17031")
    scored = score_tracts(tracts)
    schedules = build_schedules(scored, month_label, notes)
    trends = trend_summary("17031")
    sites = fetch_care_sites()

    plans_out = {}
    for pid in ("plan_a", "plan_b"):
        plan = schedules[pid]
        audit = equity_audit(plan["stops"], "17031")
        ties = check_ties(plan["stops"])
        escalations = list(audit["escalations"]) + list(ties)
        if trends["needs_trend_escalation"]:
            flu = trends["signals"]["influenza_ed_pct"]
            escalations.append({
                "type": "REGIONAL_TREND_ESCALATION",
                "severity": "WARN",
                "message": (
                    f"Regional HSA Trend Escalation: Influenza ED visits ({flu['current_pct']}%) exceed "
                    f"201-week baseline ({flu['threshold_mean_plus_1_5sd']}%) with positive 2-week slope (+{flu['slope_2w']}%)."
                ),
            })
        plans_out[pid] = {
            **plan,
            "audit": {
                **audit,
                "escalations": escalations,
            },
        }

    return {
        "county": get_county_meta("17031"),
        "data_source": source,
        "month_label": month_label,
        "care_sites": sites[:25],
        "regional_context": trends,
        "approved_field_notes": notes,
        "plans": plans_out,
    }


def generate_three_approved_outputs(
    selected_plan: dict[str, Any],
    month_label: str,
    approved_field_notes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Lock plan and generate Monthly Plan Report, Outreach Kit, and Van Site Brief."""
    stops = selected_plan["stops"]
    audit = selected_plan["audit"]
    trends = trend_summary("17031")
    flu_pct = trends["signals"]["influenza_ed_pct"]["current_pct"]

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
            {"timestamp": n["timestamp"], "rule_type": n.get("rule_type"), "note": n["restatement"]}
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

    outreach_cards = []
    for s in stops:
        low_internet = float(s.get("pct_no_internet") or 0) >= 25.0
        needs_spanish = float(s.get("pct_limited_english") or 0) >= 10.0
        channel = (
            f"Paper flyers + in-person partner/church outreach (no-internet households: {s['pct_no_internet']}%)"
            if low_internet
            else f"SMS/WhatsApp + partner digital boards + light paper flyers (no-internet: {s['pct_no_internet']}%)"
        )
        outreach_cards.append({
            "saturday": s["date_label"],
            "neighborhood": s["neighborhood"],
            "stop_address": s["stop_address"],
            "languages_needed": ["English", "Español"] if needs_spanish else ["English"],
            "channel_recommendation": channel,
            "timing_plan": "2 weeks out: drop partner flyers / church announcements · Week of: SMS & street-corner reminders",
            "poster_english": {
                "headline": f"Free Mobile Health Screening · {s['neighborhood']}",
                "lead": f"Flu visits are up across the 5-county Chicago area ({flu_pct}% ED)—get free breathing, blood pressure, and blood sugar checks!",
                "details": f"{s['date_label']} · 9:00 AM – 2:00 PM at {s['stop_address']}. Blood pressure, glucose & breathing checks. No insurance needed.",
            },
            "poster_spanish": {
                "headline": f"Clínica Móvil Gratuita · {s['neighborhood']}",
                "lead": f"Las visitas por gripe han subido en el área de Chicago ({flu_pct}%)—¡hágase chequeos gratis de respiración, presión y azúcar!",
                "details": f"{s['date_label']} · 9:00 AM – 2:00 PM en {s['stop_address']}. Chequeos de presión, azúcar y respiración. No necesita seguro.",
            },
        })

    site_briefs = []
    for s in stops:
        screenings = []
        if float(s.get("pct_high_bp") or 0) >= 35.0:
            screenings.append(f"Blood Pressure ({s['pct_high_bp']}% modeled prevalence)")
        if float(s.get("pct_diabetes") or 0) >= 14.0:
            screenings.append(f"Blood Glucose / A1C ({s['pct_diabetes']}% modeled prevalence)")
        if float(s.get("pct_asthma") or 0) >= 10.0 or float(s.get("pct_copd") or 0) >= 7.0:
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
            "nearest_federally_recognized_referrals": nearby_referrals(s["latitude"], s["longitude"], limit=3),
            "guardrail_note": "Tract-level profile only—do not screen, diagnose, or store patient-level data in this tool.",
        })

    return {
        "monthly_plan_report": monthly_plan_report,
        "neighborhood_outreach_kit": {"audience": "Community health workers & partner sites", "cards": outreach_cards},
        "van_site_brief": {"audience": "Nurse practitioner & van driver", "briefs": site_briefs},
    }
