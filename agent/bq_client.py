"""Live BigQuery & Data Lane bridge (`a4i_health.v_planner_siting`, `audit_demographics`, `v_county_context`).

When `USE_LIVE_BQ=true` (after `bash scripts/load.sh 17031` and `python3 scripts/build_data_lane.py`),
queries the exact Data Lane BigQuery tables. Otherwise falls back cleanly to `data_mock.py`.
"""

from __future__ import annotations

import os
from typing import Any

from .data_mock import (
    COOK_ACS_DEMOGRAPHICS_ISOLATED,
    COOK_CARE_SITES,
    COOK_DISEASE_WEEKLY_SERIES,
    COOK_TRACTS,
    COUNTY_META,
)

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "qwiklabs-gcp-00-93e8f826303d")
DATASET = os.getenv("A4I_DATASET", os.getenv("BQ_DATASET", "a4i_health"))
USE_LIVE_BQ = os.getenv("USE_LIVE_BQ", "false").lower() in ("1", "true", "yes")

# Human-readable Cook County / Chicago Community Area labels for top tracts
COOK_TRACT_LABELS = {
    "17031400800": "Washington Park",
    "17031834600": "Greater Grand Crossing",
    "17031431302": "South Shore",
    "17031431301": "South Shore",
    "17031838800": "West Elsdon / Gage Park",
    "17031671100": "West Englewood",
    "17031510300": "South Deering",
    "17031813301": "Cicero",
    "17031843900": "Pilsen",
    "17031840700": "Little Village",
    "17031681100": "Englewood",
    "17031540101": "Riverdale / Altgeld Gardens",
    "17031826800": "Ford Heights",
    "17031251800": "Austin",
    "17031140400": "Albany Park",
    "17031700302": "Burbank / Ashburn",
    "17031831600": "Belmont Cragin / Elmwood Park",
    "17031612200": "Back of the Yards / New City",
    "17031191301": "Belmont Cragin",
}


def _get_bq_client():
    from google.cloud import bigquery
    return bigquery.Client(project=PROJECT_ID)


def fetch_cook_tracts(county_fips: str = "17031") -> tuple[list[dict[str, Any]], str]:
    """Return (tracts, data_source_tag) from `a4i_health.v_planner_siting` or mock."""
    if not USE_LIVE_BQ:
        return COOK_TRACTS, "mock_cook_17031"
    try:
        client = _get_bq_client()
        sql = f"""
        SELECT
          geo_id,
          COALESCE(tract_name, CONCAT('Tract ', geo_id)) AS neighborhood,
          CONCAT(COALESCE(tract_name, CONCAT('Tract ', geo_id)), ', Cook County, IL') AS stop_address,
          total_pop,
          latitude,
          longitude,
          pct_uninsured_18_64 AS pct_uninsured,
          100.0 - COALESCE(pct_missed_checkup, 35.0) AS pct_checkup,
          pct_no_vehicle,
          pct_lack_transport,
          km_to_any_care,
          km_to_safety_net,
          km_to_safety_net_statewide,
          extra_km_if_uninsured,
          border_clinic_closer_flag,
          nearest_statewide_safety_net_name,
          multilingual_outreach_flag,
          offline_flyer_priority_flag,
          van_need_score,
          naive_van_need_score,
          van_need_rank,
          unmet_care_score,
          access_gap_score,
          mobility_barrier_score,
          COALESCE(hpsa_score, 0) AS hpsa_score
        FROM `{PROJECT_ID}.{DATASET}.v_planner_siting`
        WHERE STARTS_WITH(geo_id, '{county_fips}')
        ORDER BY van_need_rank ASC
        """
        rows = [dict(r) for r in client.query(sql).result()]
        if rows:
            # Fill optional chronic/SVI defaults and enrich tract labels with neighborhood + coords
            for r in rows:
                gid = r["geo_id"]
                tname = r.get("neighborhood") or f"Tract {gid}"
                area = COOK_TRACT_LABELS.get(gid)
                if area:
                    r["neighborhood"] = f"{area} ({tname})"
                else:
                    r["neighborhood"] = tname
                lat = float(r.get("latitude") or 0)
                lon = float(r.get("longitude") or 0)
                r["stop_address"] = f"{r['neighborhood']} · ({lat:.4f}, {lon:.4f}), Cook County, IL"
                r.setdefault("pct_high_bp", 35.0)
                r.setdefault("pct_diabetes", 15.0)
                r.setdefault("pct_asthma", 11.0)
                r.setdefault("pct_copd", 7.5)
                r.setdefault("pct_mobility_difficulty", 15.0)
                r.setdefault("pct_age_65_plus", 13.0)
                r.setdefault("pct_age_17_under", 24.0)
                r.setdefault("pct_limited_english", 25.0 if r.get("multilingual_outreach_flag") else 5.0)
                r.setdefault("pct_no_internet", 30.0 if r.get("offline_flyer_priority_flag") else 15.0)
                r.setdefault("pctile_uninsured", round((r.get("unmet_care_score") or 50.0) / 100.0, 2))
                r.setdefault("pctile_no_vehicle", round((r.get("mobility_barrier_score") or 50.0) / 100.0, 2))
            return rows, f"bigquery:{PROJECT_ID}.{DATASET}.v_planner_siting"
    except Exception:
        pass
    return COOK_TRACTS, "mock_cook_17031_fallback"


def fetch_care_sites() -> list[dict[str, Any]]:
    if not USE_LIVE_BQ:
        return COOK_CARE_SITES
    try:
        client = _get_bq_client()
        sql = f"""
        SELECT
          COALESCE(site_kind, 'Safety-Net Clinic') AS name,
          site_kind,
          latitude,
          longitude,
          COALESCE(TOT_OPER_HR_PER_WEEK, 40) AS tot_oper_hr_per_week,
          county_geo_id AS county_fips,
          site_kind IN ('FQHC', 'HRSA Health Center') AS is_safety_net
        FROM `{PROJECT_ID}.{DATASET}.care_sites_state`
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
        LIMIT 250
        """
        rows = [dict(r) for r in client.query(sql).result()]
        if rows:
            return rows
    except Exception:
        pass
    return COOK_CARE_SITES


def fetch_disease_weekly_series(county_fips: str = "17031") -> list[dict[str, Any]]:
    if not USE_LIVE_BQ:
        return COOK_DISEASE_WEEKLY_SERIES
    try:
        client = _get_bq_client()
        sql = f"""
        SELECT CAST(week_end AS STRING) AS week_end, covid_ed_pct, influenza_ed_pct, rsv_ed_pct
        FROM `{PROJECT_ID}.{DATASET}.disease_weekly`
        WHERE CAST(fips AS INT64) = {int(county_fips)}
        ORDER BY week_end ASC
        """
        rows = [dict(r) for r in client.query(sql).result()]
        if rows:
            return rows
    except Exception:
        pass
    return COOK_DISEASE_WEEKLY_SERIES


def fetch_acs_demographics_isolated(geo_ids: list[str]) -> dict[str, dict[str, float]]:
    """ISOLATED AUDITOR ONLY: Fetch demographics from `a4i_health.audit_demographics` or isolated mock."""
    if not USE_LIVE_BQ:
        return {gid: COOK_ACS_DEMOGRAPHICS_ISOLATED.get(gid, {}) for gid in geo_ids}
    try:
        client = _get_bq_client()
        in_list = ",".join(f"'{g}'" for g in geo_ids)
        sql = f"""
        SELECT
          geo_id,
          pct_minority,
          pct_black_non_hisp AS pct_black,
          pct_hispanic
        FROM `{PROJECT_ID}.{DATASET}.audit_demographics`
        WHERE geo_id IN ({in_list})
        """
        out = {}
        for r in client.query(sql).result():
            out[r["geo_id"]] = {
                "pct_minority": round(float(r["pct_minority"] or 0), 1),
                "pct_black": round(float(r["pct_black"] or 0), 1),
                "pct_hispanic": round(float(r["pct_hispanic"] or 0), 1),
                "pct_low_income_200fpl": 45.0,
            }
        if out:
            return out
    except Exception:
        pass
    return {gid: COOK_ACS_DEMOGRAPHICS_ISOLATED.get(gid, {}) for gid in geo_ids}


def get_county_meta(county_fips: str = "17031") -> dict[str, Any]:
    return COUNTY_META.get(county_fips, COUNTY_META["17031"])
