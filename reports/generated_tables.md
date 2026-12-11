# ServiceMate V18 — Report Metrics Generated from the Unedited Log

- **Unedited Log Source:** `/sessions/rcw-01maaeofwuuoxrdmyfckwr29/mnt/servicemate-v18/final/logs/servicemate_runs.jsonl`
- **Total Log Lines:** `1006`
- **PII Redaction Audit:** `PASS (0 PII leaks)` (redaction markers applied: `92`)

## 1. Master Telemetry Table by Experiment Tag (Direct from Unedited Log)

| Experiment Tag | LLM Calls | Tool Calls | Prompt Tokens | Completion Tokens | Total Tokens | Mean Latency (ms) | P95 Latency (ms) | Est. Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_header` | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |
| `task1_lifecycle` | 6 | 5 | 7,858 | 723 | 8,581 | 1910.8 | 2320.1 | $0.005757 |
| `task2a_prompt_v1` | 26 | 0 | 33,503 | 4,536 | 38,039 | 2815.1 | 4487.1 | $0.042137 |
| `task2a_prompt_v2` | 20 | 0 | 37,791 | 3,042 | 40,833 | 2724.9 | 3305.0 | $0.039751 |
| `task2b_zero_shot` | 20 | 0 | 21,771 | 4,463 | 26,234 | 3048.7 | 3488.6 | $0.033065 |
| `task2c_recovery_stress` | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |
| `task2d_react_temp_0_0` | 22 | 13 | 32,767 | 2,496 | 35,263 | 2436.6 | 3454.9 | $0.033935 |
| `task2d_react_temp_0_5` | 22 | 13 | 32,994 | 2,542 | 35,536 | 3007.9 | 3907.1 | $0.034278 |
| `task2d_temp_0_0` | 6 | 0 | 11,341 | 996 | 12,337 | 2645.0 | 3408.2 | $0.012241 |
| `task2d_temp_0_3` | 6 | 0 | 11,341 | 995 | 12,336 | 2719.6 | 3718.4 | $0.012237 |
| `task2d_temp_0_7` | 6 | 0 | 11,341 | 919 | 12,260 | 2461.2 | 3482.8 | $0.011952 |
| `task3_baseline_multistep` | 7 | 9 | 4,456 | 286 | 4,742 | 2907.5 | 6511.9 | $0.004415 |
| `task3_react_multistep` | 22 | 18 | 32,794 | 2,427 | 35,221 | 2743.3 | 3224.5 | $0.033697 |
| `task3c_simple_baseline` | 4 | 4 | 2,508 | 113 | 2,621 | 1893.1 | 2242.5 | $0.002305 |
| `task3c_simple_react` | 12 | 4 | 17,181 | 1,348 | 18,529 | 2744.3 | 4944.0 | $0.017941 |
| `task3d_failures` | 17 | 10 | 20,930 | 2,205 | 23,135 | 2106.9 | 3837.3 | $0.016711 |
| `task3d_restart_proc1` | 2 | 1 | 2,718 | 291 | 3,009 | 1961.3 | 1988.0 | $0.001984 |
| `task3d_restart_proc2` | 0 | 1 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |
| `task4ab_state_and_stm` | 18 | 9 | 26,133 | 2,423 | 28,556 | 870.0 | 1567.1 | $0.013897 |
| `task4c_retrieval_compare` | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |
| `task4c_session1_nov15` | 3 | 2 | 4,776 | 357 | 5,133 | 1669.8 | 2537.3 | $0.002821 |
| `task4c_session2_nov20` | 2 | 0 | 3,812 | 454 | 4,266 | 1278.5 | 1651.2 | $0.002279 |
| `task4c_session3_nov26` | 3 | 0 | 5,737 | 582 | 6,319 | 1123.8 | 1745.9 | $0.003176 |
| `task4c_session4_verify_forget` | 1 | 0 | 1,905 | 226 | 2,131 | 1692.2 | 1692.2 | $0.001136 |
| `task4e_token_budget` | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |
| `task5a_model_primary` | 46 | 17 | 70,109 | 5,615 | 75,724 | 2473.5 | 3724.1 | $0.073638 |
| `task5a_model_secondary` | 47 | 17 | 71,644 | 6,174 | 77,818 | 901.5 | 1175.8 | $0.036928 |
| `task5b_optimized_router` | 36 | 15 | 50,338 | 5,352 | 55,690 | 1728.0 | 4194.7 | $0.036485 |
| `task5b_primary_default_effort` | 47 | 17 | 72,096 | 5,456 | 77,552 | 3839.1 | 6162.8 | $0.074532 |
| `task6a_v18_shared_family` | 15 | 5 | 19,711 | 1,924 | 21,635 | 1431.9 | 3431.5 | $0.012682 |
| `task6b_grounding_verifier` | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | $0.000000 |

### Run Provenance (from the `run_header` log event)

- **Provider / Models:** `gemini` — primary `gemini-3.8-flash`, secondary `gemini-3.5-flash-lite` (Gemini reasoning effort: `low`)
- **Host:** `WTLC02Z34LYLVDQ` | GPU: `none` | Python `3.15.0` | git `d70f517`
- **Library versions:** openai 3.66.0, tiktoken 0.14.0, pydantic 2.14.4, streamlit 1.68.0

### Reliability & Validation Counters (whole log)

- **Task 2(c) validation tiers on real NLU turns:** `{'tier0_direct': 132, 'tier2_llm_retry': 1}` (tier0 = valid first try, tier1 = JSON repaired in code, tier2 = LLM self-correction, tier3 = safe fallback)
- **LLM retries after 429/5xx/timeouts:** `0`
- **Grounding verifier interventions (replaced an ungrounded reply):** `0`
- **Assistant replies recorded (`turn_result`):** `158`
- **Experiment tasks that failed:** `none`

### Task 7(a) Response Quality Ratings (reports/quality_ratings_filled.csv)

| Criterion | Mean (1–5) | Ratings |
|---|---:|---:|
| correctness | 5.0 | 60 |
| grounding | 5.0 | 60 |
| completeness | 4.82 | 60 |
| tone | 4.83 | 60 |

- **Inter-rater agreement (within 1 point):** `100.0%` over 30 sampled replies

## 2. Task 2 — Prompting & Structured Output Results

| Configuration | 1st-Try JSON Valid % | Post-Recovery Valid % | Intent Exact % | Missing-Slot Catch % | Multi-Ask Complete % | Out-of-Scope Catch % | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| System v1 + Few-Shot CoT | 70.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 38,039 |
| System v2 + Zero-Shot | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 26,234 |
| System v2 + Few-Shot CoT (Final) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 40,833 |

**2(d) ReAct-turn temperature sweep (multi-step cases):**

| ReAct Temperature | Cases | Format Re-prompts | Avg Steps | Total Tokens | Reached Confirmation/Answer % | Max-Steps Hit | Grounding Interventions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 7 | 0 | 2.14 | 35,263 | 100.0% | 0 | 0 |
| 0.5 | 7 | 0 | 2.14 | 35,536 | 100.0% | 0 | 0 |

## 3. Task 3 — ReAct Loop vs Single-Shot Baseline

- **Custom ReAct Multi-Step DB End-State Completion:** `100.0%`
- **Single-Shot Baseline Multi-Step Completion (same confirmation turn given):** `50.0%`
- **Duplicate Mutation Prevented by Idempotency Ledger:** `True`
- **Fresh-Process Restart Recovery Reservation Created:** `{'reservation_id': 'RES-307', 'status': 'active'}`
- **Backend fault on a CONFIRMED reservation handled honestly (no success claim, DB unchanged):** `True`
- **Error mid-loop adaptation (TC-37):** errors seen `['OUT_OF_STOCK']`, adapted `True`, passed `True`

**Where each approach does better — simple single-step lookups vs dependent multi-step tasks:**

| Agent | Simple lookups: all keywords % | Avg tokens | Avg LLM calls | Avg wall-clock (ms) | Multi-step DB end-state % |
|---|---:|---:|---:|---:|---:|
| Custom ReAct loop | 100.0% | 4632.2 | 3.0 | 8251.1 | 100.0% |
| Single-shot baseline | 100.0% | 655.2 | 1.0 | 1896.2 | 50.0% |

## 4. Task 4 — Short-Term Memory, Long-Term Memory & Token Budget

| STM Strategy | Context Tokens | Turns Compressed/Dropped | Retains Turn 1 ('Dune') | Retains Turn 3 ('Fines') |
|---|---:|---:|:---:|:---:|
| Sliding Window (k=4) | 283 | 6 | False | False |
| Rolling Summary + Buffer (k=2) | 409 | 8 | True | True |

- **3-Session Fresh-Restart Forget Verified Clean (Session 4):** `True`

**4(e) Token budget on the real prompt parts (10-turn session): FIFO vs priority-aware**

| Budget (total/reply) | Strategy | Prompt budget | Tokens before | Tokens after | Items cut | LTM kept | STM msgs kept | Top semantic memory kept | Latest turn kept |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| default_4096_800 | fifo | 3296 | 1930 | 1930 | 0 | 8 | 20 | True | True |
| default_4096_800 | priority | 3296 | 1930 | 1930 | 0 | 8 | 20 | True | True |
| tight_fixed_plus_50pct_memory | fifo | 1427 | 1930 | 1406 | 12 | 8 | 8 | True | True |
| tight_fixed_plus_50pct_memory | priority | 1427 | 1930 | 1406 | 12 | 8 | 8 | True | True |
| very_tight_fixed_plus_20pct_memory | fifo | 1126 | 1930 | 1123 | 20 | 8 | 0 | True | False |
| very_tight_fixed_plus_20pct_memory | priority | 1126 | 1930 | 1116 | 21 | 5 | 2 | True | True |

- Measured prompt parts of the 10-turn session: fixed (ReAct base + tools + state + turn) `925` tokens, memory (LTM + STM) `1005` tokens; tight tiers keep 50% / 20% of the memory parts.

## 5. Task 5 — Model Comparison, Optimization & Monthly Cost Projection

| Run | Quality % (all keywords AND intent exact) | LLM Calls | Total Tokens | Avg Tokens/Turn | Mean Latency (ms) | Measured Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| Primary (`gemini-3.8-flash`) Unoptimized | 100.0% | 46 | 75,724 | 3786.2 | 2473.54 | $0.073638 |
| Secondary (`gemini-3.5-flash-lite`) Unoptimized | 85.0% | 47 | 77,818 | 3890.9 | 901.51 | $0.036928 |
| **Optimized (FAQ Fast-Path + Tiered Router + Tool Pruning)** | **100.0%** | **36** | **55,690** | **2784.5** | **1727.98** | **$0.036485** |


**5(b) part 2 — generation setting at the model level (Gemini `reasoning_effort`), primary model, optimisation off:**

| reasoning_effort | Quality % | LLM Calls | Total Tokens | Mean Latency (ms) | P95 Latency (ms) | Measured Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| default (provider) | 100.0% | 47 | 77,552 | 3839.13 | 6162.79 | $0.074532 |
| **low (used in the system)** | **100.0%** | **46** | **75,724** | **2473.54** | **3724.05** | **$0.073638** |

- Low effort vs default: `1.2%` cost and `35.6%` mean-latency reduction at the quality shown.

- **Workload Assumption:** 500 conversations/day x 5 turns/conv x 30 days = 75,000 turns/month
- **Projected Monthly Cost (Before Optimization):** `$276.15`
- **Projected Monthly Cost (After Optimization):** `$136.80` (`50.5%` cost reduction, `26.5%` token reduction)

## 6. Task 6 — V18 Shared Family Account & GroundingVerifier Improvement

- **V18 Shared Family Account Tests (6 scenarios incl. PIN, wrong-PIN and shared-fact edge cases) All Passed:** `True`
- **Own Improvement (GroundingVerifier) Hallucination Catch Rate:** `100.0%`
- **Own Improvement (GroundingVerifier) False Positive Rate:** `0.0%`
