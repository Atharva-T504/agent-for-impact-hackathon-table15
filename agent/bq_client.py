"""Live BigQuery & MCP Toolbox data bridge with automatic mock fallback.

When `USE_LIVE_BQ=true` (e.g. on Cloud Run / Cloud Shell after `bash scripts/load.sh 17031`),
queries `<project>.a4i_health` and `bigquery-public-data.census_bureau_acs.censustract_2020_5yr`
directly via BigQuery. Otherwise falls back cleanly to `data_mock.py`.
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
DATASET = os.getenv("BQ_DATASET", "a4i_health")
USE_LIVE_BQ = os.getenv("USE_LIVE_BQ", "false").lower() in ("1", "true", "yes")


def _get_bq_client():
    from google.cloud import bigquery
    return bigquery.Client(project=PROJECT_ID)


def fetch_cook_tracts(county_fips: str = "17031") -> tuple[list[dict[str, Any]], str]:
    """Return (tracts, data_source_tag)."""
    if not USE_LIVE_BQ:
        return COOK_TRACTS, "mock_cook_17031"
    try:
        client = _get_bq_client()
        sql = f"""
        WITH hpsa AS (
          SELECT LPAD(CAST(GEO_ID AS STRING), 11, '0') AS geo_id, MAX(HPSA_SCORE) AS hpsa_score
          FROM `{PROJECT_ID}.{DATASET}.shortage_areas`
          GROUP BY 1
        )
        SELECT
          LPAD(CAST(b.geo_id AS STRING), 11, '0') AS geo_id,
          CONCAT('Tract ', LPAD(CAST(b.geo_id AS STRING), 11, '0')) AS neighborhood,
          CONCAT('Census Tract ', LPAD(CAST(b.geo_id AS STRING), 11, '0'), ', Cook County, IL') AS stop_address,
          b.total_pop,
          b.latitude,
          b.longitude,
          b.pct_uninsured,
          b.pctile_uninsured,
          b.pct_no_vehicle,
          b.pctile_no_vehicle,
          b.pct_lack_transport,
          b.pct_checkup,
          b.pct_high_bp,
          b.pct_diabetes,
          b.pct_asthma,
          b.pct_copd,
          b.pct_mobility_difficulty,
          b.pct_age_65_plus,
          b.pct_age_17_under,
          b.pct_limited_english,
          b.pct_no_internet,
          b.svi_socioeconomic,
          b.svi_household,
          b.svi_housing_transport,
          COALESCE(h.hpsa_score, 0) AS hpsa_score,
          a.km_to_any_care,
          a.km_to_safety_net,
          a.extra_km_if_uninsured
        FROM `{PROJECT_ID}.{DATASET}.burden_tracts` b
        JOIN `{PROJECT_ID}.{DATASET}.tract_access` a
          ON LPAD(CAST(b.geo_id AS STRING), 11, '0') = LPAD(CAST(a.geo_id AS STRING), 11, '0')
        LEFT JOIN hpsa h
          ON LPAD(CAST(b.geo_id AS STRING), 11, '0') = h.geo_id
        WHERE STARTS_WITH(LPAD(CAST(b.geo_id AS STRING), 11, '0'), '{county_fips}')
        """
        rows = [dict(r) for r in client.query(sql).result()]
        if rows:
            return rows, f"bigquery:{PROJECT_ID}.{DATASET}"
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
          COALESCE(site_name, site_kind, 'Safety-Net Clinic') AS name,
          site_kind,
          latitude,
          longitude,
          COALESCE(TOT_OPER_HR_PER_WEEK, 40) AS tot_oper_hr_per_week,
          SITE_POP_TYP_DESC,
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
    """ISOLATED AUDITOR ONLY: Fetch ACS demographics from BigQuery or isolated mock."""
    if not USE_LIVE_BQ:
        return {gid: COOK_ACS_DEMOGRAPHICS_ISOLATED.get(gid, {}) for gid in geo_ids}
    try:
        client = _get_bq_client()
        in_list = ",".join(f"'{g}'" for g in geo_ids)
        sql = f"""
        SELECT
          LPAD(CAST(geo_id AS STRING), 11, '0') AS geo_id,
          SAFE_DIVIDE((total_pop - white_non_hispanic_pop) * 100.0, NULLIF(total_pop, 0)) AS pct_minority,
          SAFE_DIVIDE(black_pop * 100.0, NULLIF(total_pop, 0)) AS pct_black,
          SAFE_DIVIDE(hispanic_pop * 100.0, NULLIF(total_pop, 0)) AS pct_hispanic
        FROM `bigquery-public-data.census_bureau_acs.censustract_2020_5yr`
        WHERE LPAD(CAST(geo_id AS STRING), 11, '0') IN ({in_list})
        """
        out = {}
        for r in client.query(sql).result():
            out[r["geo_id"]] = {
                "pct_minority": round(float(r["pct_minority"] or 0), 1),
                "pct_black": round(float(r["pct_black"] or 0), 1),
                "pct_hispanic": round(float(r["pct_hispanic"] or 0), 1),
            }
        if out:
            return out
    except Exception:
        pass
    return {gid: COOK_ACS_DEMOGRAPHICS_ISOLATED.get(gid, {}) for gid in geo_ids}


def get_county_meta(county_fips: str = "17031") -> dict[str, Any]:
    return COUNTY_META.get(county_fips, COUNTY_META["17031"])
