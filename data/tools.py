"""
Custom Python ADK Function Tools — Data Lane Handoff for Agent Lane.

Important Architecture Rules Enforced Here:
1. INFORMATION ISOLATION:
   - `propose_clinic_schedule`, `inspect_tract_detail`, and `get_county_scale_guardrails`
     ONLY query `planner_siting_tracts` and `county_context_guardrails` (ZERO race/ethnicity columns).
   - `audit_clinic_schedule` is EXCLUSIVELY for the Equity Auditor Agent and is the ONLY tool
     that queries `audit_demographics` (CDC/ATSDR SVI 2022 Theme 3).
2. GEMINI / ADK SCHEMA COMPATIBILITY:
   - All parameters use primitive types (`int`, `float`, `bool`, `str`) with defaults so
     `google-adk` wraps them cleanly as FunctionTools without schema errors.
"""

from __future__ import annotations

import math
import os
import subprocess
from typing import Any

from google.cloud import bigquery

DATASET = os.environ.get("A4I_DATASET", "a4i_health")
LOCATION = os.environ.get("A4I_BQ_LOCATION", "US")

_KNOWN_LIMITATIONS_AND_EXCLUSIONS: dict[str, str] = {
    "bus_transit_travel_time": (
        "No license-clean federal dataset of bus/transit travel time to healthcare exists "
        "(the national transit-accessibility dataset is CC BY-NC and excluded). We report "
        "measured straight-line ST_DISTANCE (km) plus federal HPSA_SCORE (which folds in a "
        "travel-time term where designated)."
    ),
    "free_and_county_clinics": (
        "Facility layers include federal CMS-certified and HRSA-funded sites only; no national "
        "list of free, charitable, or county clinics exists. Every distance is therefore an "
        "upper bound—the real nearest option may be closer."
    ),
    "pharmacies": (
        "Excluded: no federal pharmacy file provides locations without individual-level PII "
        "(CMS pharmacy file has NPIs without addresses; NPPES contains practitioner names and "
        "often home addresses)."
    ),
    "other_mobile_clinics": (
        "Excluded: no open-licensed bulk national registry of mobile clinic routes exists "
        "(scraping proprietary registries is prohibited). Local outreach coordination is required."
    ),
    "asthma_and_disease_counts": (
        "CDC PLACES values (pct_asthma, pct_diabetes, pct_copd, pct_high_bp, pct_uninsured_18_64) "
        "are modeled small-area prevalence estimates (%), NOT measured patient counts."
    ),
    "neighborhood_covid_or_flu": (
        "NSSP disease_weekly is computed at the multi-county Health Service Area (HSA) level and "
        "written onto each county FIPS. Never claim COVID, flu, or RSV is rising in a specific "
        "neighborhood or tract."
    ),
    "individual_patients": (
        "Place-based (census tract >= 250 residents) only. Individual/patient-level data is "
        "strictly prohibited—never identify, triage, or advise individuals."
    ),
}

_BQ_CLIENT: bigquery.Client | None = None


def _get_bq() -> tuple[bigquery.Client, str]:
    global _BQ_CLIENT
    proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if not proj:
        try:
            proj = subprocess.check_output(
                ["gcloud", "config", "get-value", "project"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if proj == "(unset)":
                proj = ""
        except Exception:
            proj = ""
    if _BQ_CLIENT is None:
        _BQ_CLIENT = bigquery.Client(project=proj or None, location=LOCATION)
    return _BQ_CLIENT, (proj or _BQ_CLIENT.project)


def _query_df(bq: bigquery.Client, sql: str) -> Any:
    import pandas as pd
    rows = [dict(r.items()) for r in bq.query(sql).result()]
    return pd.DataFrame(rows)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if hasattr(v, "item"):
        return v.item()
    return v


def propose_clinic_schedule(
    num_saturdays: int = 4,
    min_spacing_km: float = 4.5,
    use_naive_incounty_distance: bool = False,
    exclude_tract_ids: str = "",
) -> dict[str, Any]:
    """Selects ranked Saturday mobile-clinic census tracts using ONLY race-blind structural/health data.

    Args:
        num_saturdays: Number of Saturday mobile clinic stops to schedule (default 4).
        min_spacing_km: Minimum straight-line km between selected van stops so all 4 Saturdays
            do not cluster on adjacent blocks (set 0.0 for an unspaced naive draft, 4.5 for spaced).
        use_naive_incounty_distance: If True, ranks using in-county clinic distances only
            (ignoring closer safety-net clinics just across the county border). Default False.
        exclude_tract_ids: Optional comma-separated 11-digit tract IDs rejected by a prior audit
            iteration (e.g. '13121007808,13121010305').

    Returns:
        Dictionary containing `saturday_stops` (with tract-level justifications & flyer language flags),
        `runner_up_tracts` (explaining why nearby/next-ranked tracts were not selected), and
        `methodology_and_scale_notes`.
    """
    bq, proj = _get_bq()
    T = f"{proj}.{DATASET}"
    score_col = "naive_van_need_score" if use_naive_incounty_distance else "van_need_score"

    excluded = {
        x.strip().zfill(11)
        for x in exclude_tract_ids.split(",")
        if x.strip()
    }

    sql = f"""
    SELECT
      geo_id,
      tract_name,
      total_pop,
      latitude,
      longitude,
      {score_col} AS active_score,
      van_need_score,
      naive_van_need_score,
      van_need_rank,
      unmet_care_score,
      access_gap_score,
      mobility_barrier_score,
      ROUND(pct_uninsured_18_64, 1) AS pct_uninsured_18_64,
      ROUND(pct_uninsured_all_ages, 1) AS pct_uninsured_all_ages,
      ROUND(uninsured_gap, 1) AS uninsured_gap_18_64_vs_all,
      ROUND(pct_checkup, 1) AS pct_routine_checkup,
      ROUND(pct_missed_checkup, 1) AS pct_missed_checkup,
      ROUND(pct_diabetes, 1) AS pct_diabetes,
      ROUND(pct_high_bp, 1) AS pct_high_bp,
      ROUND(pct_asthma, 1) AS pct_asthma,
      ROUND(pct_copd, 1) AS pct_copd,
      ROUND(pct_no_vehicle, 1) AS pct_no_vehicle,
      ROUND(pct_lack_transport, 1) AS pct_lack_transport,
      ROUND(pct_mobility_difficulty, 1) AS pct_mobility_difficulty,
      ROUND(pct_age_65_plus, 1) AS pct_age_65_plus,
      ROUND(pct_limited_english, 1) AS pct_limited_english,
      ROUND(pct_no_internet, 1) AS pct_no_internet,
      km_to_any_care,
      km_to_safety_net,
      extra_km_if_uninsured,
      km_to_safety_net_statewide,
      cross_border_km_saved,
      border_clinic_closer_flag,
      nearest_in_county_safety_net_name,
      nearest_statewide_safety_net_name,
      nearest_statewide_safety_net_city,
      nearest_safety_net_hours_wk,
      hpsa_score,
      hpsa_score_norm,
      is_hpsa_designated,
      hpsa_status_note,
      multilingual_outreach_flag,
      offline_flyer_priority_flag
    FROM `{T}.planner_siting_tracts`
    WHERE COALESCE(total_pop, 0) >= 250
    ORDER BY {score_col} DESC, COALESCE(hpsa_score, 0) DESC, total_pop DESC
    """
    df = _query_df(bq, sql)

    selected: list[dict[str, Any]] = []
    runners_up: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        rec = {k: _clean_val(v) for k, v in row.to_dict().items()}
        gid = str(rec["geo_id"])

        if gid in excluded:
            if len(runners_up) < 5:
                runners_up.append({
                    "geo_id": gid,
                    "tract_name": rec["tract_name"],
                    "van_need_score": rec["van_need_score"],
                    "reason_not_picked": (
                        "Excluded during audit/revision (e.g. out-of-county safety-net clinic "
                        f"{rec['nearest_statewide_safety_net_name']} in {rec['nearest_statewide_safety_net_city']} "
                        f"is {rec['km_to_safety_net_statewide']} km away vs {rec['km_to_safety_net']} km in-county)."
                    ),
                })
            continue

        # Check spacing against already-selected Saturday stops
        too_close_to: dict[str, Any] | None = None
        min_dist_seen = None
        if min_spacing_km > 0 and selected and rec.get("latitude") is not None and rec.get("longitude") is not None:
            for prev in selected:
                if prev.get("latitude") is None or prev.get("longitude") is None:
                    continue
                d_km = _haversine_km(
                    float(rec["latitude"]),
                    float(rec["longitude"]),
                    float(prev["latitude"]),
                    float(prev["longitude"]),
                )
                if d_km < min_spacing_km:
                    too_close_to = prev
                    min_dist_seen = round(d_km, 2)
                    break

        if too_close_to is not None:
            if len(runners_up) < 5:
                runners_up.append({
                    "geo_id": gid,
                    "tract_name": rec["tract_name"],
                    "van_need_score": rec["van_need_score"],
                    "pct_uninsured_18_64": rec["pct_uninsured_18_64"],
                    "pct_no_vehicle": rec["pct_no_vehicle"],
                    "km_to_safety_net_statewide": rec["km_to_safety_net_statewide"],
                    "reason_not_picked": (
                        f"Within {min_dist_seen} km of selected Saturday #{too_close_to['saturday_number']} "
                        f"({too_close_to['tract_name']}, {too_close_to['geo_id']}). Residents here fall "
                        f"inside Saturday #{too_close_to['saturday_number']}'s catchment so the van can "
                        f"reach a distinct underserved corridor on its remaining Saturdays."
                    ),
                })
            continue

        if len(selected) < num_saturdays:
            rec["saturday_number"] = len(selected) + 1
            rec["why_picked_summary"] = (
                f"{rec['tract_name']} ({gid}, pop {int(rec['total_pop']):,}): "
                f"{rec['pct_uninsured_18_64']}% uninsured working-age adults (18-64), "
                f"{rec['pct_missed_checkup']}% without a routine checkup, "
                f"{rec['pct_no_vehicle']}% of households with no vehicle, and "
                f"{rec['km_to_safety_net_statewide']} km straight-line to the nearest federally "
                f"recognized safety-net clinic ({rec['km_to_safety_net']} km in-county)."
            )
            selected.append(rec)
        elif len(runners_up) < 5 and selected:
            runners_up.append({
                "geo_id": gid,
                "tract_name": rec["tract_name"],
                "van_need_score": rec["van_need_score"],
                "pct_uninsured_18_64": rec["pct_uninsured_18_64"],
                "pct_no_vehicle": rec["pct_no_vehicle"],
                "km_to_safety_net_statewide": rec["km_to_safety_net_statewide"],
                "reason_not_picked": (
                    f"Ranked below the 4 selected Saturday stops on composite unmet-care, "
                    f"safety-net distance, and no-vehicle score ({rec['van_need_score']} vs "
                    f"Saturday #4's {selected[-1]['van_need_score']}); prioritized for Month 2 rotation."
                ),
            })

    return {
        "saturday_stops": selected,
        "runner_up_tracts": runners_up,
        "methodology_and_scale_notes": {
            "race_used_as_input": False,
            "headline_uninsured_metric": "CDC PLACES adults aged 18-64 (`pct_uninsured_18_64`), chosen explicitly because Medicare covers 65+ (`pct_uninsured_all_ages` from SVI is kept separately).",
            "score_formula": "0.40 * UnmetCareNeed + 0.35 * SafetyNetAccessGap + 0.25 * MobilityBarrier (percentile-ranked across residential tracts >= 250 pop).",
            "spatial_resolutions_used": {
                "burden_and_mobility": "Census tract (~4,000 residents) — CDC PLACES 2025 (modeled prevalence) & CDC SVI 2022 Themes 1/2/4 (ACS 5-year estimates).",
                "facility_distance": "Measured straight-line ST_DISTANCE (upper bound; federal CMS/HRSA facilities only; excludes non-federal free/county clinics & pharmacies).",
                "excluded_from_ranking": "PM2.5 (`exposure_tracts`, 12 km grid) and NSSP (`disease_weekly`, multi-county HSA) are deliberately excluded from tract ranking due to coarse spatial resolution.",
            },
        },
        "known_limitations_and_exclusions": _KNOWN_LIMITATIONS_AND_EXCLUSIONS,
    }


def audit_clinic_schedule(tract_ids_csv: str) -> dict[str, Any]:
    """Post-hoc Equity & Rigor Audit of a proposed clinic schedule (AUDITOR AGENT ONLY).

    Joins proposed 11-digit `geo_id`s against `a4i_health.audit_demographics` (CDC SVI 2022
    Theme 3 racial/ethnic distributions — hidden from the Planner) and checks:
      1. Geographic clustering (< 3.5 km between any two Saturday stops).
      2. County-border clinic mirages (tracts that look far from in-county care but sit near
         an out-of-county safety-net clinic in `care_sites_state`).
      3. Population-weighted racial/ethnic and limited-English coverage vs county baseline.

    Args:
        tract_ids_csv: Comma-separated 11-digit census tract IDs proposed by the Planner
            (e.g. '13121010214,13121007808,13121008601,13121010510').

    Returns:
        Structured audit report with `audit_verdict` ('APPROVED' or 'REVISE_REQUIRED'),
        `issues_found`, `demographic_comparison`, and concrete revision instructions.
    """
    bq, proj = _get_bq()
    T = f"{proj}.{DATASET}"

    tract_ids = [x.strip().zfill(11) for x in tract_ids_csv.split(",") if x.strip()]
    if not tract_ids:
        return {"audit_verdict": "REVISE_REQUIRED", "issues_found": ["No tract IDs supplied to audit."]}

    # Pull all county tracts joined with SVI Theme 3 audit_demographics
    q = f"""
    SELECT
      p.geo_id,
      p.tract_name,
      p.total_pop,
      p.latitude,
      p.longitude,
      p.pct_uninsured_18_64,
      p.pct_no_vehicle,
      p.pct_limited_english,
      p.km_to_safety_net,
      p.km_to_safety_net_statewide,
      p.cross_border_km_saved,
      p.border_clinic_closer_flag,
      p.nearest_statewide_safety_net_name,
      p.nearest_statewide_safety_net_city,
      p.multilingual_outreach_flag,
      a.pct_minority,
      a.pct_black_non_hisp,
      a.pct_hispanic,
      a.pct_asian_non_hisp,
      a.pct_white_non_hisp_est,
      a.svi_theme3_racial_ethnic_index
    FROM `{T}.planner_siting_tracts` p
    LEFT JOIN `{T}.audit_demographics` a USING (geo_id)
    WHERE COALESCE(p.total_pop, 0) > 0
    """
    all_df = _query_df(bq, q)
    sel_df = all_df[all_df["geo_id"].isin(tract_ids)].copy()

    issues: list[str] = []
    clustered_pairs: list[dict[str, Any]] = []
    border_mirage_tracts: list[str] = []

    found_ids = set(sel_df["geo_id"].astype(str)) if not sel_df.empty else set()
    missing_ids = sorted(set(tract_ids) - found_ids)
    if missing_ids:
        issues.append(
            f"UNMATCHED TRACT IDS: {missing_ids} were not found in `planner_siting_tracts`. "
            f"Cannot approve an audit for nonexistent or zero-population tracts."
        )

    # Check 1: Spatial clustering among proposed Saturday stops (< 3.5 km)
    sel_rows = sel_df.to_dict("records")
    for i in range(len(sel_rows)):
        for j in range(i + 1, len(sel_rows)):
            r1, r2 = sel_rows[i], sel_rows[j]
            if (
                r1.get("latitude") is None or r1.get("longitude") is None
                or r2.get("latitude") is None or r2.get("longitude") is None
            ):
                continue
            d_km = _haversine_km(
                float(r1["latitude"]),
                float(r1["longitude"]),
                float(r2["latitude"]),
                float(r2["longitude"]),
            )
            if d_km < 3.5:
                clustered_pairs.append({
                    "tract_a": r1["geo_id"],
                    "tract_b": r2["geo_id"],
                    "distance_km": round(d_km, 2),
                })
                issues.append(
                    f"SPATIAL CLUSTERING: {r1['tract_name']} ({r1['geo_id']}) and "
                    f"{r2['tract_name']} ({r2['geo_id']}) are only {d_km:.2f} km apart. "
                    f"Parking the van in the same catchment twice leaves other underserved corridors unserved."
                )

    # Check 2: County-line border mirage (in-county distance inflated vs statewide safety-net)
    for r in sel_rows:
        sn_sw = r.get("km_to_safety_net_statewide")
        if bool(r.get("border_clinic_closer_flag")) and sn_sw is not None and float(sn_sw) < 3.5:
            border_mirage_tracts.append(str(r["geo_id"]))
            issues.append(
                f"COUNTY-LINE BORDER MIRAGE: {r['tract_name']} ({r['geo_id']}) is {r['km_to_safety_net']} km "
                f"from an in-county clinic, but only {r['km_to_safety_net_statewide']} km from "
                f"{r['nearest_statewide_safety_net_name']} ({r['nearest_statewide_safety_net_city']}) "
                f"just across the county border."
            )

    # Check 3: Post-hoc population-weighted demographic distribution vs county baseline
    def _wavg(frame: Any, col: str) -> float | None:
        if col not in frame.columns:
            return None
        sub = frame[[col, "total_pop"]].dropna()
        if sub.empty or sub["total_pop"].sum() == 0:
            return None
        return float((sub[col] * sub["total_pop"]).sum() / sub["total_pop"].sum())

    demo_cols = [
        ("racial_ethnic_minority_all", "pct_minority"),
        ("black_non_hispanic", "pct_black_non_hisp"),
        ("hispanic_latino", "pct_hispanic"),
        ("asian_non_hispanic", "pct_asian_non_hisp"),
        ("white_non_hispanic_est", "pct_white_non_hisp_est"),
        ("limited_english_proficiency", "pct_limited_english"),
    ]
    demo_comp: dict[str, Any] = {}
    for label, col in demo_cols:
        plan_pct = _wavg(sel_df, col)
        cnty_pct = _wavg(all_df, col)
        if plan_pct is not None and cnty_pct is not None:
            ratio = round(plan_pct / cnty_pct, 2) if cnty_pct > 0 else None
            demo_comp[label] = {
                "selected_stops_pop_weighted_pct": round(plan_pct, 1),
                "county_pop_weighted_pct": round(cnty_pct, 1),
                "difference_percentage_points": round(plan_pct - cnty_pct, 1),
                "parity_ratio": ratio,
            }

    # Check Hispanic/Latino & Multilingual outreach alignment
    spanish_tracts = [
        str(r["geo_id"]) for r in sel_rows if float(r.get("pct_limited_english") or 0) >= 5.0
    ]

    verdict = "REVISE_REQUIRED" if issues else "APPROVED"
    revision_guidance = (
        "Re-run `propose_clinic_schedule` with `min_spacing_km=4.5`, "
        "`use_naive_incounty_distance=False`, and `exclude_tract_ids` set to any flagged "
        "border-mirage tracts."
        if issues
        else "Plan passes geographic spacing, cross-border clinic verification, and post-hoc equity audit."
    )

    return {
        "audit_verdict": verdict,
        "audited_tract_ids": tract_ids,
        "total_population_in_selected_tracts": int(sel_df["total_pop"].sum()),
        "issues_found": issues,
        "flagged_clustered_pairs": clustered_pairs,
        "flagged_border_mirage_tracts": border_mirage_tracts,
        "demographic_comparison": demo_comp,
        "tracts_requiring_spanish_bilingual_flyers": spanish_tracts,
        "audit_methodology_note": (
            "Evaluated post-hoc against `a4i_health.audit_demographics` (CDC/ATSDR SVI 2022 Theme 3). "
            "Race/ethnicity was strictly excluded from the Planner's model inputs and table schema."
        ),
        "revision_guidance": revision_guidance,
    }


def get_county_scale_guardrails() -> dict[str, Any]:
    """Returns county-wide regional respiratory trends, PM2.5 context, and HPSA status with mandatory scale guardrails."""
    bq, proj = _get_bq()
    T = f"{proj}.{DATASET}"
    df = _query_df(bq, f"SELECT * FROM `{T}.county_context_guardrails` LIMIT 1")
    if df.empty:
        return {"error": "county_context_guardrails table is empty; run scripts/build_data_lane.py first."}
    row = {k: _clean_val(v) for k, v in df.iloc[0].to_dict().items()}
    row["known_limitations_and_exclusions"] = _KNOWN_LIMITATIONS_AND_EXCLUSIONS
    return row


def inspect_tract_detail(tract_geo_id: str) -> dict[str, Any]:
    """Returns full race-blind health, mobility, distance, and outreach profile for one 11-digit census tract.

    Args:
        tract_geo_id: 11-digit census tract FIPS string (e.g. '13121010214').
    """
    bq, proj = _get_bq()
    T = f"{proj}.{DATASET}"
    gid = tract_geo_id.strip().zfill(11)
    cfg = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("gid", "STRING", gid)]
    )
    import pandas as pd
    rows = [
        dict(r.items())
        for r in bq.query(
            f"SELECT * FROM `{T}.planner_siting_tracts` WHERE geo_id = @gid LIMIT 1",
            job_config=cfg,
        ).result()
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return {"error": f"Tract {gid} not found in planner_siting_tracts."}
    return {k: _clean_val(v) for k, v in df.iloc[0].to_dict().items()}
