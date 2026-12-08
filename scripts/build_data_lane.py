#!/usr/bin/env python3
"""
Data Lane Pipeline — A4I 2026 Challenge 5 (Table 15)
Target default: Fulton County, GA (13121) in dataset `a4i_health`.

What this script builds on top of the 8 base tables from c5_01_load_explore.ipynb:
  1. `a4i_health.audit_demographics` (AUDITOR-ONLY TABLE)
     Pulls CDC/ATSDR SVI 2022 Theme 3 racial/ethnic columns for the county,
     replaces -999 sentinels with NULL, zero-pads geo_id to 11 chars, and keeps
     these columns strictly out of all Planner tables/views.
  2. `a4i_health.planner_siting_tracts` + view `a4i_health.v_planner_siting` (PLANNER-SAFE)
     Zero racial/ethnic columns. Enriches `burden_tracts` + `tract_access` with:
       - Cross-county-border safety-net distance (`care_sites_state`) & border mirage flag
       - Nearest safety-net clinic name, weekly operating hours (`TOT_OPER_HR_PER_WEEK`), & 5km supply depth
       - 2 km catchment-hub reach (`catchment_2km_uninsured_pop`, `catchment_hub_score`)
       - Pre-flipped `pct_missed_checkup` (100 - pct_checkup, so higher = worse)
       - Carless x distance interaction (`carless_access_burden`), `uninsured_pop_est`, & PM2.5 tail days
       - Communication flags (`pct_limited_english`, `pct_no_internet`)
       - Defensible 0-100 `van_need_score` (40% Unmet Care, 35% Access Gap, 25% Mobility)
       - Explicit spatial resolution & provenance tags on every row
  3. `a4i_health.county_context_guardrails` + view `a4i_health.v_county_context`
     Scale-locked summary of 4-county HSA respiratory ED trends (`disease_weekly`),
     12 km grid PM2.5 (`exposure_tracts`), HPSA withdrawal findings (`shortage_areas`),
     and the 7-item exclusions/limitations guardrail.
  4. Runs Data Lane validation checks and prints a live summary + sample Equity Audit.

Usage in Cloud Shell (from repo root):
    python3 scripts/build_data_lane.py
    python3 scripts/build_data_lane.py --county-fips 13121
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from typing import Any

import pandas as pd
import requests
from google.cloud import bigquery

SVI_URL = (
    "https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
    "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2"
)
SVI_CITATION = (
    "Centers for Disease Control and Prevention / Agency for Toxic Substances and Disease "
    "Registry / Geospatial Research, Analysis, and Services Program. CDC/ATSDR Social "
    "Vulnerability Index 2022 Database US."
)
UA = {"User-Agent": "A4I2026-challenge5-table15-datalane"}


def resolve_project() -> str:
    proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if proj:
        return proj
    try:
        proj = subprocess.check_output(
            ["gcloud", "config", "get-value", "project"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if proj and proj != "(unset)":
            return proj
    except Exception:
        pass
    return bigquery.Client().project


def get_json(url: str, params: dict[str, Any] | None = None, tries: int = 5) -> dict[str, Any]:
    delay = 2.5
    for attempt in range(tries):
        try:
            resp = requests.get(url, params=params, timeout=120, headers=UA)
        except Exception as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"{url} failed: {exc}") from exc
            time.sleep(delay + random.uniform(0, 1.0))
            delay *= 2
            continue

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt == tries - 1:
                raise RuntimeError(f"{url} HTTP {resp.status_code} after {tries} tries")
            time.sleep(delay + random.uniform(0, 1.0))
            delay *= 2
            continue

        if resp.status_code != 200:
            raise RuntimeError(f"{url} HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        if "error" in data and data["error"]:
            err_str = str(data["error"]).lower()
            if any(k in err_str for k in ("cannot find field", "invalid field", "invalid where")):
                raise RuntimeError(f"Deterministic ArcGIS error: {data['error']}")
            if attempt == tries - 1:
                raise RuntimeError(f"Transient ArcGIS error persisted: {data['error']}")
            time.sleep(delay + random.uniform(0, 1.0))
            delay *= 2
            continue
        return data
    raise RuntimeError(f"{url} exhausted retries")


def pull_svi_audit_demographics(county_fips: str) -> pd.DataFrame:
    """Pulls ONLY post-hoc Equity Audit demographics (SVI Theme 3) for `county_fips`."""
    print(f"[1/4] Pulling CDC/ATSDR SVI 2022 Theme 3 audit demographics for {county_fips}...")
    meta = get_json(SVI_URL, {"f": "json"})
    available = {f["name"] for f in meta.get("fields", [])}

    # Candidate SVI 2022 Theme 3 (Racial & Ethnic Minority Status) fields.
    # Checked dynamically against `available` so publisher field-list differences never crash.
    candidate_map = {
        "FIPS": "geo_id",
        "LOCATION": "svi_tract_location",
        "E_TOTPOP": "svi_total_pop",
        "EP_MINRTY": "pct_minority",
        "EPL_MINRTY": "pctile_minority",
        "RPL_THEME3": "svi_theme3_racial_ethnic_index",
        "EP_AFAM": "pct_black_non_hisp",
        "EP_HISP": "pct_hispanic",
        "EP_ASIAN": "pct_asian_non_hisp",
        "EP_AIAN": "pct_aian_non_hisp",
        "EP_NHPI": "pct_nhpi_non_hisp",
        "EP_TWOMORE": "pct_two_or_more_races",
        "EP_OTHERRACE": "pct_other_race_non_hisp",
    }
    use_fields = [f for f in candidate_map if f in available]
    missing_fields = [f for f in candidate_map if f not in available]
    print(f"      SVI fields available: {len(use_fields)} (absent/skipped: {missing_fields or 'none'})")

    rows: list[dict[str, Any]] = []
    offset, page = 0, 1000
    while True:
        payload = get_json(
            f"{SVI_URL}/query",
            {
                "where": f"FIPS LIKE '{county_fips}%'",
                "outFields": ",".join(use_fields),
                "returnGeometry": "false",
                "orderByFields": "FIPS",
                "resultOffset": offset,
                "resultRecordCount": page,
                "f": "json",
            },
        )
        feats = payload.get("features", [])
        rows.extend(f["attributes"] for f in feats)
        if len(feats) < page:
            break
        offset += page

    if not rows:
        raise RuntimeError(f"SVI returned 0 rows for FIPS LIKE '{county_fips}%'.")

    df = pd.DataFrame(rows)
    sentinel_nulled = 0
    for col in use_fields:
        if col in ("FIPS", "LOCATION"):
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad_mask = df[col] == -999
        n_bad = int(bad_mask.sum())
        if n_bad:
            sentinel_nulled += n_bad
            df.loc[bad_mask, col] = None

    print(f"      Pulled {len(df):,} tracts; nulled {sentinel_nulled} '-999' sentinel cell(s).")

    s = df["FIPS"].astype("string").str.strip().str.zfill(11)
    df["FIPS"] = s.where(s.notna(), None)
    df = df.rename(columns={k: v for k, v in candidate_map.items() if k in df.columns})

    # Derive estimated non-Hispanic White % when EP_MINRTY is present (100 - EP_MINRTY)
    if "pct_minority" in df.columns:
        df["pct_white_non_hisp_est"] = (100.0 - df["pct_minority"]).round(1)

    df["audit_only_notice"] = (
        "RESTRICTED TO POST-HOC EQUITY AUDIT. Forbidden as a Planner/Siting input."
    )
    df["source_citation"] = SVI_CITATION

    for col in df.columns:
        if df[col].isna().all() and df[col].dtype == "object":
            df[col] = df[col].astype("string")
    return df


def _query_df(bq: bigquery.Client, sql: str) -> pd.DataFrame:
    """Runs a BigQuery SQL query and returns a DataFrame without requiring pyarrow."""
    rows = [dict(r.items()) for r in bq.query(sql).result()]
    return pd.DataFrame(rows)


def load_audit_table(bq: bigquery.Client, project: str, dataset: str, df: pd.DataFrame) -> int:
    ref = f"{project}.{dataset}.audit_demographics"
    clean_df = df.where(pd.notna(df), None)
    records = clean_df.to_dict(orient="records")
    # Convert any pandas/numpy scalars to native Python types for JSON upload
    for rec in records:
        for k, v in list(rec.items()):
            if pd.isna(v):
                rec[k] = None
            elif hasattr(v, "item"):
                rec[k] = v.item()
    schema = []
    for col in clean_df.columns:
        if col in ("geo_id", "svi_tract_location", "audit_only_notice", "source_citation"):
            schema.append(bigquery.SchemaField(col, "STRING"))
        elif col == "svi_total_pop":
            schema.append(bigquery.SchemaField(col, "INT64"))
        else:
            schema.append(bigquery.SchemaField(col, "FLOAT64"))

    cfg = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE",
        schema=schema,
    )
    bq.load_table_from_json(records, ref, job_config=cfg).result()
    tbl = bq.get_table(ref)
    tbl.description = (
        "AUDITOR-ONLY: CDC/ATSDR SVI 2022 Theme 3 racial/ethnic tract estimates for post-hoc "
        "equity auditing of mobile clinic siting plans. Must NEVER be queried by Planner."
    )
    bq.update_table(tbl, ["description"])
    print(f"      Loaded {ref}: {tbl.num_rows:,} rows.")
    return tbl.num_rows


def build_planner_siting_table(bq: bigquery.Client, project: str, dataset: str) -> int:
    print("[2/4] Building Planner-safe table `planner_siting_tracts` & view `v_planner_siting`...")
    T = f"{project}.{dataset}"
    burden_cols = {f.name for f in bq.get_table(f"{T}.burden_tracts").schema}
    lack_transport_expr = (
        "b.pct_lack_transport"
        if "pct_lack_transport" in burden_cols
        else "CAST(NULL AS FLOAT64) AS pct_lack_transport"
    )
    sql = f"""
    CREATE OR REPLACE TABLE `{T}.planner_siting_tracts`
    OPTIONS(
      description="PLANNER-SAFE tract siting table. Zero race/ethnicity columns. Combines CDC PLACES 2025, SVI Themes 1/2/4, in-county & statewide safety-net clinic distances, 5km supply depth, 2km catchment-hub reach, HPSA_SCORE, carless x distance interaction, and composite van_need_score."
    ) AS
    WITH tracts AS (
      SELECT
        b.geo_id,
        CONCAT(
          'Tract ',
          CAST( SAFE_CAST(SUBSTR(b.geo_id, 6, 4) AS INT64) AS STRING ),
          CASE WHEN SUBSTR(b.geo_id, 10, 2) = '00' THEN '' ELSE CONCAT('.', SUBSTR(b.geo_id, 10, 2)) END
        ) AS tract_name,
        b.total_pop,
        b.latitude,
        b.longitude,
        ST_GEOGPOINT(b.longitude, b.latitude) AS pt,
        -- Headline uninsured measure: working-age adults 18-64 (CDC PLACES)
        b.pct_uninsured AS pct_uninsured_18_64,
        b.pct_uninsured_all_ages,
        b.uninsured_gap,
        b.pctile_uninsured,
        ROUND(b.total_pop * (COALESCE(b.pct_uninsured, 0) / 100.0), 0) AS uninsured_pop_est,
        -- Preventive care: flip checkup direction so higher = worse unmet preventive need
        b.pct_checkup,
        ROUND(100.0 - b.pct_checkup, 1) AS pct_missed_checkup,
        -- Chronic & respiratory screenable burden (CDC PLACES modeled)
        b.pct_diabetes,
        b.pct_high_bp,
        b.pct_asthma,
        b.pct_copd,
        -- Mobility & structural barriers (CDC SVI Themes 1, 2, 4 + PLACES)
        b.pct_no_vehicle,
        b.pctile_no_vehicle,
        {lack_transport_expr},
        b.pct_mobility_difficulty,
        b.pct_selfcare_difficulty,
        b.pct_indep_living_difficulty,
        b.pct_any_disability,
        b.pct_age_65_plus,
        b.pct_age_17_under,
        b.pct_limited_english,
        b.pct_no_internet,
        b.pct_mobile_homes,
        b.pct_group_quarters,
        b.svi_socioeconomic,
        b.svi_household,
        b.svi_housing_transport,
        -- Air quality tail exceedance days ONLY (never mean_pm; 12 km grid)
        COALESCE(e.days_over_20, 0) AS days_over_20,
        COALESCE(e.days_over_25, 0) AS days_over_25
      FROM `{T}.burden_tracts` b
      LEFT JOIN `{T}.exposure_tracts` e USING (geo_id)
      WHERE b.longitude IS NOT NULL AND b.latitude IS NOT NULL
    ),
    in_county_sn AS (
      SELECT
        t.geo_id,
        ARRAY_AGG(
          STRUCT(
            s.FACILITY_NM AS name,
            s.site_kind AS kind,
            s.CMS_PROVIDER_CITY AS city,
            SAFE_CAST(s.TOT_OPER_HR_PER_WEEK AS FLOAT64) AS hours_wk,
            ROUND(ST_DISTANCE(t.pt, ST_GEOGPOINT(s.longitude, s.latitude)) / 1000.0, 2) AS km
          )
          ORDER BY ST_DISTANCE(t.pt, ST_GEOGPOINT(s.longitude, s.latitude)) ASC
          LIMIT 1
        )[OFFSET(0)] AS nearest_in_county
      FROM tracts t
      CROSS JOIN `{T}.care_sites` s
      WHERE s.site_kind IN ('FQHC', 'Health Center site')
        AND s.longitude IS NOT NULL
        AND s.latitude IS NOT NULL
      GROUP BY t.geo_id
    ),
    statewide_sn AS (
      SELECT
        t.geo_id,
        ARRAY_AGG(
          STRUCT(
            s.FACILITY_NM AS name,
            s.CMS_PROVIDER_CITY AS city,
            SAFE_CAST(s.TOT_OPER_HR_PER_WEEK AS FLOAT64) AS hours_wk,
            ROUND(ST_DISTANCE(t.pt, ST_GEOGPOINT(s.longitude, s.latitude)) / 1000.0, 2) AS km
          )
          ORDER BY ST_DISTANCE(t.pt, ST_GEOGPOINT(s.longitude, s.latitude)) ASC
          LIMIT 1
        )[OFFSET(0)] AS nearest_statewide
      FROM tracts t
      CROSS JOIN `{T}.care_sites_state` s
      WHERE s.site_kind IN ('FQHC', 'Health Center site')
        AND s.longitude IS NOT NULL
        AND s.latitude IS NOT NULL
      GROUP BY t.geo_id
    ),
    supply_5km AS (
      -- Safety-net clinic density & total weekly operating hours within 5 km (border-aware)
      SELECT
        t.geo_id,
        COUNT(s.FACILITY_NM) AS safety_net_sites_5km,
        COALESCE(SUM(SAFE_CAST(s.TOT_OPER_HR_PER_WEEK AS FLOAT64)), 0) AS safety_net_hours_5km
      FROM tracts t
      LEFT JOIN `{T}.care_sites_state` s
        ON s.site_kind IN ('FQHC', 'Health Center site')
       AND s.longitude IS NOT NULL
       AND s.latitude IS NOT NULL
       AND ST_DISTANCE(t.pt, ST_GEOGPOINT(s.longitude, s.latitude)) <= 5000
      GROUP BY t.geo_id
    ),
    catchment_2km AS (
      -- Point 1: 2 km walking/short-bus catchment coverage around each candidate hub
      SELECT
        t1.geo_id,
        COUNT(t2.geo_id) AS catchment_2km_tracts,
        COALESCE(SUM(t2.total_pop), 0) AS catchment_2km_pop,
        COALESCE(SUM(t2.uninsured_pop_est), 0) AS catchment_2km_uninsured_pop,
        COALESCE(SUM(ROUND(t2.total_pop * (COALESCE(t2.pct_no_vehicle, 0) / 100.0), 0)), 0) AS catchment_2km_carless_pop
      FROM tracts t1
      LEFT JOIN tracts t2
        ON ST_DISTANCE(t1.pt, t2.pt) <= 2000
       AND COALESCE(t2.total_pop, 0) >= 250
      GROUP BY t1.geo_id
    ),
    hpsa_tract AS (
      -- Aggregate before joining so tracts in >1 HPSA designation never duplicate rows.
      -- Allow 10- or 11-char tract GEO_IDs (7 states with FIPS < 10 strip the leading zero);
      -- exclude 4-5 char county rows and never UNION with shortage_facilities.
      SELECT
        LPAD(TRIM(CAST(GEO_ID AS STRING)), 11, '0') AS geo_id,
        MAX(HPSA_SCORE) AS hpsa_score
      FROM `{T}.shortage_areas`
      WHERE geo_id_len IN (10, 11) AND HPSA_SCORE IS NOT NULL
      GROUP BY 1
    ),
    hpsa_county_flag AS (
      SELECT COUNT(*) > 0 AS has_live_hpsa
      FROM `{T}.shortage_areas`
      WHERE geo_id_len IN (10, 11) AND HPSA_SCORE IS NOT NULL
    ),
    joined AS (
      SELECT
        t.* EXCEPT(pt),
        a.km_to_any_care,
        a.km_to_safety_net,
        a.extra_km_if_uninsured,
        sw.nearest_statewide.km AS km_to_safety_net_statewide,
        ROUND(GREATEST(a.km_to_safety_net - sw.nearest_statewide.km, 0.0), 2) AS cross_border_km_saved,
        (a.km_to_safety_net - sw.nearest_statewide.km) >= 1.5 AS border_clinic_closer_flag,
        ic.nearest_in_county.name AS nearest_in_county_safety_net_name,
        sw.nearest_statewide.name AS nearest_statewide_safety_net_name,
        sw.nearest_statewide.city AS nearest_statewide_safety_net_city,
        -- Use the matched nearest clinic's own hours (avoid attaching a different clinic's hours)
        COALESCE(sw.nearest_statewide.hours_wk, ic.nearest_in_county.hours_wk) AS nearest_safety_net_hours_wk,
        sup.safety_net_sites_5km,
        sup.safety_net_hours_5km,
        c2.catchment_2km_tracts,
        c2.catchment_2km_pop,
        c2.catchment_2km_uninsured_pop,
        c2.catchment_2km_carless_pop,
        -- Multiplicative interaction: carless households x statewide safety-net distance
        ROUND(
          COALESCE(sw.nearest_statewide.km, a.km_to_safety_net) * (t.pct_no_vehicle / 100.0),
          3
        ) AS carless_access_burden,
        h.hpsa_score,
        ROUND(COALESCE(h.hpsa_score / 25.0, 0.0), 3) AS hpsa_score_norm,
        (h.hpsa_score IS NOT NULL) AS is_hpsa_designated,
        CASE
          WHEN h.hpsa_score IS NOT NULL THEN CONCAT('Designated Primary Care HPSA (score ', CAST(CAST(h.hpsa_score AS INT64) AS STRING), '/25)')
          ELSE 'No active federal HPSA designation (absence of designation is NOT proof of adequate care)'
        END AS hpsa_status_note,
        hf.has_live_hpsa,
        -- Null-safe percentile ranks across residential tracts (0 to 100; NULL stays NULL)
        IF(t.pct_uninsured_18_64 IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(t.pct_uninsured_18_64 IS NULL, 0, 1) ORDER BY t.pct_uninsured_18_64), 1)) AS pr_uninsured,
        IF(t.pct_missed_checkup IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(t.pct_missed_checkup IS NULL, 0, 1) ORDER BY t.pct_missed_checkup), 1)) AS pr_missed_checkup,
        ROUND(50.0 * (
          COALESCE(IF(t.pct_diabetes IS NULL, NULL, PERCENT_RANK() OVER (PARTITION BY IF(t.pct_diabetes IS NULL, 0, 1) ORDER BY t.pct_diabetes)), 0) +
          COALESCE(IF(t.pct_high_bp IS NULL, NULL, PERCENT_RANK() OVER (PARTITION BY IF(t.pct_high_bp IS NULL, 0, 1) ORDER BY t.pct_high_bp)), 0)
        ), 1) AS pr_chronic_screenable,
        ROUND(50.0 * (
          COALESCE(IF(t.pct_asthma IS NULL, NULL, PERCENT_RANK() OVER (PARTITION BY IF(t.pct_asthma IS NULL, 0, 1) ORDER BY t.pct_asthma)), 0) +
          COALESCE(IF(t.pct_copd IS NULL, NULL, PERCENT_RANK() OVER (PARTITION BY IF(t.pct_copd IS NULL, 0, 1) ORDER BY t.pct_copd)), 0)
        ), 1) AS pr_respiratory,
        ROUND(100.0 * PERCENT_RANK() OVER (ORDER BY COALESCE(sw.nearest_statewide.km, a.km_to_safety_net, 0)), 1) AS pr_safety_net_dist_statewide,
        ROUND(100.0 * PERCENT_RANK() OVER (ORDER BY COALESCE(a.km_to_safety_net, 0)), 1) AS pr_safety_net_dist_incounty,
        ROUND(100.0 * PERCENT_RANK() OVER (ORDER BY COALESCE(a.extra_km_if_uninsured, 0)), 1) AS pr_safety_net_gap,
        IF(t.pct_no_vehicle IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(t.pct_no_vehicle IS NULL, 0, 1) ORDER BY t.pct_no_vehicle), 1)) AS pr_no_vehicle,
        IF(t.pct_lack_transport IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(t.pct_lack_transport IS NULL, 0, 1) ORDER BY t.pct_lack_transport), 1)) AS pr_lack_transport,
        IF(t.pct_mobility_difficulty IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(t.pct_mobility_difficulty IS NULL, 0, 1) ORDER BY t.pct_mobility_difficulty), 1)) AS pr_mobility,
        ROUND(100.0 * PERCENT_RANK() OVER (ORDER BY COALESCE(c2.catchment_2km_uninsured_pop, 0)), 1) AS pr_catchment_uninsured
      FROM tracts t
      LEFT JOIN `{T}.tract_access` a USING (geo_id)
      LEFT JOIN in_county_sn ic USING (geo_id)
      LEFT JOIN statewide_sn sw USING (geo_id)
      LEFT JOIN supply_5km sup USING (geo_id)
      LEFT JOIN catchment_2km c2 USING (geo_id)
      LEFT JOIN hpsa_tract h USING (geo_id)
      CROSS JOIN hpsa_county_flag hf
    ),
    with_interaction AS (
      SELECT
        j.*,
        IF(j.carless_access_burden IS NULL, NULL,
           ROUND(100.0 * PERCENT_RANK() OVER (PARTITION BY IF(j.carless_access_burden IS NULL, 0, 1) ORDER BY j.carless_access_burden), 1)) AS pr_carless_access
      FROM joined j
    ),
    scored AS (
      SELECT
        j.*,
        -- Pillar 1 (40%): Unmet Clinical & Insurance Need
        ROUND(
          0.35 * COALESCE(pr_uninsured, 0) +
          0.25 * COALESCE(pr_missed_checkup, 0) +
          0.25 * COALESCE(pr_chronic_screenable, 0) +
          0.15 * COALESCE(pr_respiratory, 0),
          1
        ) AS unmet_care_score,
        -- Pillar 2 (35%): Safety-Net Distance Gap + HPSA_SCORE/25 when shortage_areas has live rows
        CASE
          WHEN j.has_live_hpsa THEN ROUND(0.55 * pr_safety_net_dist_statewide + 0.25 * pr_safety_net_gap + 0.20 * (j.hpsa_score_norm * 100.0), 1)
          ELSE ROUND(0.70 * pr_safety_net_dist_statewide + 0.30 * pr_safety_net_gap, 1)
        END AS access_gap_score,
        -- Naive in-county access score (kept so Auditor can detect county-border distortion!)
        ROUND(0.70 * pr_safety_net_dist_incounty + 0.30 * pr_safety_net_gap, 1) AS naive_incounty_access_score,
        -- Pillar 3 (25%): Mobility & Transit Friction (includes carless x distance; never double-counts no_vehicle when lack_transport is NULL)
        CASE
          WHEN pr_lack_transport IS NOT NULL
            THEN ROUND(0.35 * COALESCE(pr_carless_access, 0) + 0.30 * COALESCE(pr_no_vehicle, 0) + 0.20 * pr_lack_transport + 0.15 * COALESCE(pr_mobility, 0), 1)
          ELSE ROUND(0.45 * COALESCE(pr_carless_access, 0) + 0.35 * COALESCE(pr_no_vehicle, 0) + 0.20 * COALESCE(pr_mobility, 0), 1)
        END AS mobility_barrier_score
      FROM with_interaction j
    ),
    final_scores AS (
      SELECT
        s.*,
        -- Headline "Needs the Van" Composite Score (0-100) for residential tracts (>= 250 residents)
        CASE
          WHEN COALESCE(s.total_pop, 0) < 250 THEN 0.0
          ELSE ROUND(0.40 * s.unmet_care_score + 0.35 * s.access_gap_score + 0.25 * s.mobility_barrier_score, 1)
        END AS van_need_score,
        -- Naive score without cross-border clinic check (for Draft 1 vs Draft 2 comparison)
        CASE
          WHEN COALESCE(s.total_pop, 0) < 250 THEN 0.0
          ELSE ROUND(0.40 * s.unmet_care_score + 0.35 * s.naive_incounty_access_score + 0.25 * s.mobility_barrier_score, 1)
        END AS naive_van_need_score
      FROM scored s
    )
    SELECT
      f.*,
      -- Point 1: Catchment-Hub Score blending tract urgency (75%) + 2 km neighborhood uninsured reach (25%)
      CASE
        WHEN COALESCE(f.total_pop, 0) < 250 THEN 0.0
        ELSE ROUND(0.75 * f.van_need_score + 0.25 * COALESCE(f.pr_catchment_uninsured, 0), 1)
      END AS catchment_hub_score,
      ROW_NUMBER() OVER (
        ORDER BY
          f.van_need_score DESC,
          COALESCE(f.hpsa_score, 0) DESC,
          f.total_pop DESC
      ) AS van_need_rank,
      -- Actionable Outreach / Flyer flags for Agent 3 (Explanation Agent)
      COALESCE(f.pct_limited_english, 0) >= 5.0 AS multilingual_outreach_flag,
      COALESCE(f.pct_no_internet, 0) >= 12.0 AS offline_flyer_priority_flag,
      -- Explicit Scale & Provenance Metadata
      'Census tract (~4,000 people) — CDC PLACES 2025 modeled prevalence & CDC SVI 2022 ACS 5-yr estimates' AS health_burden_resolution,
      'Straight-line ST_DISTANCE (km) from tract centroid to federally recognized CMS/HRSA facility point (upper bound; excludes non-federal free/county clinics & pharmacies)' AS access_distance_resolution
    FROM final_scores f
    """
    bq.query(sql).result()
    bq.query(
        f"CREATE OR REPLACE VIEW `{T}.v_planner_siting` AS SELECT * FROM `{T}.planner_siting_tracts`"
    ).result()
    n = bq.get_table(f"{T}.planner_siting_tracts").num_rows
    print(f"      Built `{T}.planner_siting_tracts` & `v_planner_siting`: {n:,} rows.")
    return n


def build_county_context_table(bq: bigquery.Client, project: str, dataset: str, county_fips: str) -> None:
    print("[3/4] Building scale-locked `county_context_guardrails` & view `v_county_context`...")
    T = f"{project}.{dataset}"
    sql = f"""
    CREATE OR REPLACE TABLE `{T}.county_context_guardrails`
    OPTIONS(
      description="Scale-locked county/regional context for respiratory trends (HSA resolution), PM2.5 air quality (12 km grid resolution), HRSA shortage status, and data exclusions."
    ) AS
    WITH air_quantiles AS (
      SELECT
        PERCENTILE_CONT(mean_pm, 0.10) OVER () AS p10_pm,
        PERCENTILE_CONT(mean_pm, 0.50) OVER () AS p50_pm,
        PERCENTILE_CONT(mean_pm, 0.90) OVER () AS p90_pm,
        PERCENTILE_CONT(days_over_12, 0.50) OVER () AS p50_d12,
        PERCENTILE_CONT(days_over_20, 0.50) OVER () AS p50_d20,
        PERCENTILE_CONT(days_over_25, 0.50) OVER () AS p50_d25
      FROM `{T}.exposure_tracts`
      LIMIT 1
    ),
    air AS (
      SELECT
        (SELECT COUNT(*) FROM `{T}.exposure_tracts`) AS modeled_air_tracts,
        (SELECT ROUND(MIN(mean_pm), 2) FROM `{T}.exposure_tracts`) AS pm25_min_ugm3,
        ROUND(aq.p10_pm, 3) AS pm25_p10_ugm3,
        ROUND(aq.p50_pm, 3) AS pm25_median_ugm3,
        ROUND(aq.p90_pm, 3) AS pm25_p90_ugm3,
        (SELECT ROUND(MAX(mean_pm), 2) FROM `{T}.exposure_tracts`) AS pm25_max_ugm3,
        ROUND(SAFE_DIVIDE(aq.p90_pm, aq.p10_pm), 3) AS pm25_p90_p10_ratio,
        CAST(ROUND(aq.p50_d12) AS INT64) AS median_days_pm25_over_12,
        CAST(ROUND(aq.p50_d20) AS INT64) AS median_days_pm25_over_20,
        CAST(ROUND(aq.p50_d25) AS INT64) AS median_days_pm25_over_25
      FROM air_quantiles aq
    ),
    resp_latest AS (
      SELECT
        CAST(week_end AS DATE) AS latest_week_end,
        hsa AS health_service_area_name,
        hsa_counties AS shared_across_counties,
        percent_visits_covid,
        ed_trends_covid,
        percent_visits_influenza,
        ed_trends_influenza,
        percent_visits_rsv,
        ed_trends_rsv
      FROM `{T}.disease_weekly`
      ORDER BY week_end DESC
      LIMIT 1
    ),
    resp_counts AS (
      SELECT
        COUNT(*) AS total_weeks_loaded,
        COUNTIF(percent_visits_covid IS NOT NULL) AS usable_covid_weeks
      FROM `{T}.disease_weekly`
    ),
    access_summary AS (
      SELECT
        COUNT(*) AS residential_tracts,
        SUM(total_pop) AS county_population,
        COUNTIF(extra_km_if_uninsured > 0) AS tracts_with_safety_net_gap,
        SUM(IF(km_to_safety_net > 5.0, total_pop, 0)) AS pop_over_5km_from_safety_net,
        COUNTIF(border_clinic_closer_flag) AS tracts_closer_to_out_of_county_clinic
      FROM `{T}.planner_siting_tracts`
    )
    SELECT
      '{county_fips}' AS county_fips,
      ac.residential_tracts,
      ac.county_population,
      ac.tracts_with_safety_net_gap,
      ac.pop_over_5km_from_safety_net,
      ac.tracts_closer_to_out_of_county_clinic,
      (SELECT COUNT(*) FROM `{T}.care_sites`) AS in_county_care_sites,
      (SELECT COUNTIF(site_kind IN ('FQHC', 'Health Center site')) FROM `{T}.care_sites`) AS in_county_safety_net_sites,
      (SELECT COUNT(*) FROM `{T}.shortage_areas`) AS designated_shortage_areas_count,
      (SELECT COUNT(*) FROM `{T}.shortage_facilities`) AS designated_shortage_facilities_count,
      CASE
        WHEN (SELECT COUNT(*) FROM `{T}.shortage_areas`) = 0 AND '{county_fips}' = '13121'
          THEN '0 live designated primary-care shortage AREAS in Fulton County (all 99 federal HPSA component rows are Proposed For Withdrawal). Absence of live HPSA designation is a policy status finding, NOT proof that neighborhoods have adequate providers.'
        WHEN (SELECT COUNT(*) FROM `{T}.shortage_areas`) = 0
          THEN '0 live designated primary-care shortage AREAS in this county. Silence is not safety.'
        ELSE 'Live HRSA primary-care shortage area designations present.'
      END AS shortage_area_guardrail,
      rl.latest_week_end,
      rc.usable_covid_weeks,
      rc.total_weeks_loaded,
      rl.health_service_area_name,
      rl.shared_across_counties,
      rl.percent_visits_covid,
      rl.ed_trends_covid,
      rl.percent_visits_influenza,
      rl.ed_trends_influenza,
      rl.percent_visits_rsv,
      rl.ed_trends_rsv,
      CASE
        WHEN rl.percent_visits_covid IS NULL
         AND rl.percent_visits_influenza IS NULL
         AND rl.percent_visits_rsv IS NULL
        THEN 'DATA_UNAVAILABLE'
        ELSE 'AVAILABLE'
      END AS disease_data_status,
      CONCAT(
        'REGIONAL ONLY (Health Service Area: ',
        COALESCE(rl.health_service_area_name, 'unknown'),
        ' — shared identically across ',
        COALESCE(rl.shared_across_counties, 'multiple counties'),
        '). NEVER claim respiratory ED visits are rising in a specific tract or street.'
      ) AS disease_resolution_guardrail,
      air.modeled_air_tracts,
      air.pm25_min_ugm3,
      air.pm25_p10_ugm3,
      air.pm25_median_ugm3,
      air.pm25_p90_ugm3,
      air.pm25_max_ugm3,
      air.pm25_p90_p10_ratio,
      air.median_days_pm25_over_12,
      air.median_days_pm25_over_20,
      air.median_days_pm25_over_25,
      CONCAT(
        '12 KM EPA MODELING GRID wearing 11-digit tract IDs (p90/p10 ratio = ',
        CAST(air.pm25_p90_p10_ratio AS STRING),
        'x). Valid ONLY for county-level context and seasonal bad-air day preparedness; NEVER use to rank tracts.'
      ) AS air_resolution_guardrail,
      'EXCLUSIONS & LIMITATIONS (7): (1) No license-clean federal bus/transit travel-time dataset—distances are straight-line ST_DISTANCE plus HPSA_SCORE where designated; (2) Federal CMS/HRSA facilities only (excludes free, charitable, and county clinics—distances are upper bounds); (3) Pharmacies excluded (no PII-free federal location file; NPPES contains practitioner PII); (4) No open-licensed national mobile clinic registry; (5) CDC PLACES values are modeled small-area estimates, not patient counts; (6) NSSP respiratory trends are multi-county HSA-level, never tract-level; (7) Place-based (>=250 pop) only—no individual patient data, triage, or medical advice.' AS data_exclusions_guardrail
    FROM air
    CROSS JOIN resp_latest rl
    CROSS JOIN resp_counts rc
    CROSS JOIN access_summary ac
    """
    bq.query(sql).result()
    bq.query(
        f"CREATE OR REPLACE VIEW `{T}.v_county_context` AS SELECT * FROM `{T}.county_context_guardrails`"
    ).result()
    print(f"      Built `{T}.county_context_guardrails` & `v_county_context`: 1 summary row.")


def validate_and_preview(bq: bigquery.Client, project: str, dataset: str) -> None:
    print("[4/4] Running Data Lane verification & live preview...")
    T = f"{project}.{dataset}"

    # 1. Structural firewall check: NO racial/ethnic columns in planner_siting_tracts
    planner_cols = {f.name.lower() for f in bq.get_table(f"{T}.planner_siting_tracts").schema}
    forbidden_tokens = ("race", "ethnic", "minority", "minrty", "black", "afam", "hisp", "asian", "white", "theme3")
    leaked = [c for c in planner_cols if any(tok in c for tok in forbidden_tokens)]
    if leaked:
        raise RuntimeError(f"FIREWALL BREACH: forbidden columns found in planner_siting_tracts: {leaked}")
    print("      PASS  Planner firewall check: 0 race/ethnicity columns in `planner_siting_tracts`.")

    # 2. Audit join & sentinel check
    q_audit_chk = f"""
    SELECT
      COUNT(*) AS total_burden,
      COUNT(a.geo_id) AS matched_audit,
      COUNTIF(a.pct_minority = -999) AS surviving_sentinels
    FROM `{T}.burden_tracts` b
    LEFT JOIN `{T}.audit_demographics` a USING (geo_id)
    """
    chk = _query_df(bq, q_audit_chk).iloc[0]
    ratio = chk["matched_audit"] / max(chk["total_burden"], 1)
    assert ratio >= 0.95, f"Audit join too low: {ratio:.1%}"
    assert int(chk["surviving_sentinels"]) == 0, "Surviving -999 sentinel in audit_demographics!"
    print(
        f"      PASS  Audit join check: {int(chk['matched_audit'])}/{int(chk['total_burden'])} "
        f"tracts matched ({ratio:.1%}), 0 surviving `-999` sentinels."
    )

    # 3. Print Top 8 Siting Candidates
    top = _query_df(bq, f"""
      SELECT
        van_need_rank AS rk,
        geo_id,
        tract_name,
        total_pop,
        ROUND(van_need_score, 1) AS score,
        ROUND(catchment_hub_score, 1) AS hub_score,
        CAST(catchment_2km_uninsured_pop AS INT64) AS unins_2km,
        ROUND(pct_uninsured_18_64, 1) AS unins_18_64,
        ROUND(pct_no_vehicle, 1) AS no_veh,
        km_to_safety_net_statewide AS km_sn_state,
        border_clinic_closer_flag AS border_flag
      FROM `{T}.planner_siting_tracts`
      ORDER BY van_need_rank ASC
      LIMIT 8
    """)
    print("\n--- TOP 8 TRACTS BY `van_need_score` (Planner View) ---")
    print(top.to_string(index=False))

    # 4. Preview tools.py end-to-end (Draft 1 naive vs Audit vs Draft 2 spaced)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "__file__" in globals() else os.getcwd()
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from data.tools import audit_clinic_schedule, propose_clinic_schedule

        draft1 = propose_clinic_schedule(
            num_saturdays=4, min_spacing_km=0.0, use_naive_incounty_distance=True
        )
        d1_ids = ",".join(s["geo_id"] for s in draft1["saturday_stops"])
        audit1 = audit_clinic_schedule(d1_ids)

        draft2 = propose_clinic_schedule(
            num_saturdays=4,
            min_spacing_km=4.5,
            use_naive_incounty_distance=False,
            exclude_tract_ids=",".join(audit1.get("flagged_border_mirage_tracts", [])),
        )
        d2_ids = ",".join(s["geo_id"] for s in draft2["saturday_stops"])
        audit2 = audit_clinic_schedule(d2_ids)

        print("\n--- MULTI-AGENT LOOP PREVIEW (Draft 1 -> Audit -> Revised Plan) ---")
        print(f"Draft 1 (naive top-4, no spacing): {d1_ids}")
        print(f"  -> Auditor verdict: {audit1['audit_verdict']} | Issues: {audit1['issues_found']}")
        print(f"Draft 2 (border-corrected, >=4.5km spacing): {d2_ids}")
        print(f"  -> Auditor verdict: {audit2['audit_verdict']}")
        if draft2.get("statistical_tie_warnings"):
            print(f"  -> Uncertainty / Tie Warnings: {draft2['statistical_tie_warnings']}")
        print("  -> Draft 2 Equity Comparison (Selected Stops vs County Baseline):")
        for k, v in audit2["demographic_comparison"].items():
            print(f"       {k:<26}: Plan={v['selected_stops_pop_weighted_pct']}%  vs  County={v['county_pop_weighted_pct']}%  (ratio {v['parity_ratio']}x)")
    except Exception as exc:
        print(f"\n(Skipped tools.py preview: {exc})")

    print("\nData Lane build complete! Ready for Agent, Frontend, and Story lanes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Challenge 5 Data Lane tables and views.")
    parser.add_argument("--county-fips", default="13121", help="5-digit county FIPS (default: 13121 Fulton GA)")
    parser.add_argument("--dataset", default="a4i_health", help="BigQuery dataset (default: a4i_health)")
    parser.add_argument("--location", default="US", help="BigQuery location (default: US)")
    args, _ = parser.parse_known_args()

    county_fips = str(args.county_fips).strip().zfill(5)
    project = resolve_project()
    print(f"Project: {project} | Dataset: {args.dataset} | County FIPS: {county_fips}")

    bq = bigquery.Client(project=project, location=args.location)

    audit_df = pull_svi_audit_demographics(county_fips)
    load_audit_table(bq, project, args.dataset, audit_df)
    build_planner_siting_table(bq, project, args.dataset)
    build_county_context_table(bq, project, args.dataset, county_fips)
    validate_and_preview(bq, project, args.dataset)


if __name__ == "__main__":
    main()
