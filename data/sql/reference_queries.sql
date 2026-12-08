-- ============================================================================
-- Challenge 5 (Table 15) — Data Lane Reference SQL for BigQuery MCP & Frontend
-- Dataset: `<PROJECT_ID>.a4i_health` (Cook County, IL = '17031')
-- Note: Run `python3 scripts/build_data_lane.py --county-fips 17031` first to
-- create `audit_demographics`, `planner_siting_tracts`, and `county_context_guardrails`.
-- ============================================================================

-- 1. Top 10 Siting Candidates (Planner-Safe — ZERO Race/Ethnicity Columns)
SELECT
  van_need_rank,
  geo_id,
  tract_name,
  total_pop,
  van_need_score,
  unmet_care_score,
  access_gap_score,
  mobility_barrier_score,
  ROUND(pct_uninsured_18_64, 1) AS pct_uninsured_18_64,
  ROUND(pct_missed_checkup, 1) AS pct_missed_checkup,
  ROUND(pct_no_vehicle, 1) AS pct_no_vehicle,
  ROUND(pct_lack_transport, 1) AS pct_lack_transport,
  km_to_any_care,
  km_to_safety_net,
  km_to_safety_net_statewide,
  extra_km_if_uninsured,
  hpsa_score,
  is_hpsa_designated,
  border_clinic_closer_flag,
  nearest_statewide_safety_net_name,
  multilingual_outreach_flag,
  offline_flyer_priority_flag,
  latitude,
  longitude
FROM `a4i_health.v_planner_siting`
ORDER BY van_need_rank ASC
LIMIT 10;

-- 2. Scale-Locked County & Regional Context (Air = 12km grid, Disease = HSA, HPSA = 498/934)
SELECT *
FROM `a4i_health.v_county_context`;

-- 3. Tracts Affected by the "County-Border Clinic Mirage"
--    (Far from in-county safety-net clinics, but close to a clinic in adjacent counties)
SELECT
  geo_id,
  tract_name,
  total_pop,
  km_to_safety_net AS km_incounty_safety_net,
  km_to_safety_net_statewide AS km_statewide_safety_net,
  cross_border_km_saved,
  nearest_statewide_safety_net_name,
  nearest_statewide_safety_net_city
FROM `a4i_health.v_planner_siting`
WHERE border_clinic_closer_flag = TRUE
ORDER BY cross_border_km_saved DESC;

-- 4. Post-Hoc Equity Audit Query (AUDITOR ONLY — Never expose to Planner Agent)
--    Replace the IN (...) list with your 4 selected Saturday `geo_id`s.
--    Uses SAFE_DIVIDE with non-NULL population denominators so nulled -999 tracts
--    do not bias weighted averages downward.
WITH selected_tracts AS (
  SELECT geo_id
  FROM `a4i_health.planner_siting_tracts`
  ORDER BY van_need_rank ASC
  LIMIT 4
),
plan_stats AS (
  SELECT
    'Selected 4 Saturday Tracts' AS cohort,
    COUNT(*) AS tracts,
    SUM(p.total_pop) AS population,
    ROUND(SAFE_DIVIDE(SUM(a.pct_minority * p.total_pop), SUM(IF(a.pct_minority IS NOT NULL, p.total_pop, 0))), 1) AS pct_minority,
    ROUND(SAFE_DIVIDE(SUM(a.pct_black_non_hisp * p.total_pop), SUM(IF(a.pct_black_non_hisp IS NOT NULL, p.total_pop, 0))), 1) AS pct_black,
    ROUND(SAFE_DIVIDE(SUM(a.pct_hispanic * p.total_pop), SUM(IF(a.pct_hispanic IS NOT NULL, p.total_pop, 0))), 1) AS pct_hispanic,
    ROUND(SAFE_DIVIDE(SUM(a.pct_asian_non_hisp * p.total_pop), SUM(IF(a.pct_asian_non_hisp IS NOT NULL, p.total_pop, 0))), 1) AS pct_asian,
    ROUND(SAFE_DIVIDE(SUM(p.pct_limited_english * p.total_pop), SUM(IF(p.pct_limited_english IS NOT NULL, p.total_pop, 0))), 1) AS pct_limited_english
  FROM `a4i_health.planner_siting_tracts` p
  JOIN selected_tracts st USING (geo_id)
  JOIN `a4i_health.audit_demographics` a USING (geo_id)
),
county_stats AS (
  SELECT
    'Cook County Overall' AS cohort,
    COUNT(*) AS tracts,
    SUM(p.total_pop) AS population,
    ROUND(SAFE_DIVIDE(SUM(a.pct_minority * p.total_pop), SUM(IF(a.pct_minority IS NOT NULL, p.total_pop, 0))), 1) AS pct_minority,
    ROUND(SAFE_DIVIDE(SUM(a.pct_black_non_hisp * p.total_pop), SUM(IF(a.pct_black_non_hisp IS NOT NULL, p.total_pop, 0))), 1) AS pct_black,
    ROUND(SAFE_DIVIDE(SUM(a.pct_hispanic * p.total_pop), SUM(IF(a.pct_hispanic IS NOT NULL, p.total_pop, 0))), 1) AS pct_hispanic,
    ROUND(SAFE_DIVIDE(SUM(a.pct_asian_non_hisp * p.total_pop), SUM(IF(a.pct_asian_non_hisp IS NOT NULL, p.total_pop, 0))), 1) AS pct_asian,
    ROUND(SAFE_DIVIDE(SUM(p.pct_limited_english * p.total_pop), SUM(IF(p.pct_limited_english IS NOT NULL, p.total_pop, 0))), 1) AS pct_limited_english
  FROM `a4i_health.planner_siting_tracts` p
  JOIN `a4i_health.audit_demographics` a USING (geo_id)
  WHERE p.total_pop > 0
)
SELECT * FROM plan_stats
UNION ALL
SELECT * FROM county_stats;
