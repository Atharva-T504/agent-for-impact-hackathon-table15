# Data Lane Handoff — Cook County, IL (`17031`)

**GCP Project:** `qwiklabs-gcp-00-93e8f826303d` · **Dataset:** `a4i_health` (`US`)

---

## 1. BigQuery Tables Ready for Your Team

| Table / View | Who Uses It | What It Contains |
|---|---|---|
| `a4i_health.planner_siting_tracts` (`v_planner_siting`) | **Planner Agent, Communicator, BigQuery MCP, Frontend** | **0 race/ethnicity columns** (enforced by firewall check). Combines CDC PLACES 2025, SVI Themes 1/2/4, in-county & statewide safety-net distances, clinic hours (`TOT_OPER_HR_PER_WEEK`), federal `hpsa_score` (aggregated `MAX(HPSA_SCORE)` by tract; `hpsa_score` stays `NULL` when undesignated while `hpsa_score_norm` uses `0.0`, never `UNION`ed with `shortage_facilities`), `multilingual_outreach_flag`, and `van_need_score` (0–100) |
| `a4i_health.audit_demographics` | **Equity Auditor Agent ONLY** (`audit_clinic_schedule`) | CDC/ATSDR SVI 2022 Theme 3 racial/ethnic tract estimates (`1,331` tracts, `30` `-999` sentinels nulled). **Never** expose to Planner |
| `a4i_health.county_context_guardrails` (`v_county_context`) | **All Agents, BigQuery MCP, Frontend** | Scale-locked 1-row summary for Cook County: 498 live `shortage_areas` vs 32 `shortage_facilities`, 12 km PM2.5 grid guardrail, and regional NSSP respiratory ED trend guardrail |

---

## 2. How the Agent Team Uses `data/tools.py`

Import the ready-to-use Python ADK FunctionTools directly from `data/tools.py`:

```python
from data.tools import (
    propose_clinic_schedule,      # Planner Agent ONLY (race-blind)
    audit_clinic_schedule,        # Equity Auditor Agent ONLY (sees audit_demographics)
    get_county_scale_guardrails,  # Trend / Scale Checker & Planner
    inspect_tract_detail,         # Communicator / Flyer & Site Brief Agent
)
```

### How These Map to the 4 Judge Questions
1. **Structural Isolation (Why Multi-Agent):** `propose_clinic_schedule` + `v_planner_siting` have **zero racial/ethnic columns**. Only `audit_clinic_schedule` queries `a4i_health.audit_demographics`.
2. **Shared `session.state`:**
   * **Planner** calls `propose_clinic_schedule(min_spacing_km=0.0, use_naive_incounty_distance=True)` → writes `state.plan` (Draft 1).
   * **Equity Auditor** reads `state.plan`, calls `audit_clinic_schedule(...)` → writes `state.audit` (`audit_verdict = "REVISE_REQUIRED"` if stops cluster `<3.5 km` or hit a county-border clinic mirage).
   * **Planner** revises with `min_spacing_km=4.5, use_naive_incounty_distance=False, exclude_tract_ids=...` → writes revised `state.plan` (Draft 2).
3. **Conflicting Prompts:**
   * **Scale Checker / Auditor:** *"Hedge, cite exact spatial resolution (tract vs 12 km grid vs multi-county HSA), refuse overreach, report `HPSA_SCORE` NULLs as 'no active federal designation' rather than 'no shortage'."*
   * **Communicator:** *"Warm, plain language, 6th-grade reading level, English + Spanish when `multilingual_outreach_flag=True`."*
4. **System Rejects Its Own First Answer:** Draft 1 (naive clustering / border mirage) → rejected by `audit_clinic_schedule` → revised to Draft 2.

---

## 3. Scoring Methodology & Measured vs. Modeled Split

* **`van_need_score` (0–100, residential tracts `>= 250` pop):**
  * **40% Unmet Care Need (100% Modeled — CDC PLACES 2025):** Individual `PERCENT_RANK()` on working-age uninsured 18–64 (`pct_uninsured_18_64`), missed checkups (`100 - pct_checkup`), diabetes, high BP, asthma, and COPD.
  * **35% Safety-Net Access Gap (Measured Geometry + Federal HPSA):** `55%` statewide safety-net distance (`ST_DISTANCE` upper bound) + `25%` uninsured extra-km gap + `20%` `COALESCE(hpsa_score / 25.0, 0) * 100`.
  * **25% Mobility Barrier (Survey + Modeled):** `pct_no_vehicle` (SVI/ACS survey), `pct_lack_transport` (falls back to `pct_no_vehicle` if absent), `pct_mobility_difficulty` (PLACES modeled).

---

## 4. Cook County (`17031`) Key Facts & Traps for Story Lane

* **Only county in the challenge with ALL signals populated:** `1,328` PLACES tracts (`5,275,505` residents), live `shortage_areas` (**498 designated of 934**—436 `Proposed For Withdrawal` filtered out!), live `shortage_facilities` (**32**, including **MCC-Chicago federal jail**—never `UNION` with `shortage_areas`!), and live `disease_weekly` respiratory trends.
* **Safety-net gap:** **308 of 1,328 tracts (23%)** travel further for a safety-net clinic than for any care site; worst safety-net distance is **20.7 km**.
* **Measured vs. Modeled caveats:** Straight-line distance is an **upper bound** (federal CMS/HRSA sites only; excludes free/county clinics & pharmacies); PLACES rates are **modeled estimates**; PM2.5 is a **12 km grid** (county/bad-air days only); `disease_weekly` is a **multi-county Health Service Area** (never neighborhood-level).
