# ServiceMate — Library Services Conversational Agent (Group 125 • Variant V18)

**BITS Pilani WILP • AIMLCZG521 Conversational AI — Group Assignment 1**

- **Group Number:** 125
- **Assigned Variant:** **V18**
- **Domain:** **Library Services** (catalog search, availability checks, confirmed reservations, loan renewals, reservation cancellations, fine checks, shared family account management)
- **Special Challenge (#3):** **Shared Family Account** — Two people share one account; shared facts (`shared_address`, `plan_tier`, `home_branch`, `shared_loan_limit`) are visible to all members while each member's private preferences, loans, reservations, fines, and episodic history are strictly isolated in code and SQL.
- **Own Improvement (Task 6):** **Post-Generation Claim-to-Tool Grounding Verifier** (`src/validation/grounding_verifier.py`) — Deterministically verifies claimed reservation/loan/book IDs, mutation confirmations, and fine figures against verified tool outputs before any reply reaches the patron.

---

## 1. Quickstart

### Option A: Jupyter notebook (used for the final runs on BITS Prayogshala; works in any JupyterLab)
1. Clone or upload `servicemate-v18/` into the JupyterLab workspace.
2. Open [`notebooks/runner.ipynb`](notebooks/runner.ipynb).
3. Run cells 1–7 in order:
   - Cell 1 runs `scripts/preflight.py` (checks Python, packages, GPU presence and outbound connectivity to the LLM providers).
   - Cell 3 safely writes `.env` (gitignored, never committed).
   - Cell 4 runs the automated unit & integration test suite.
   - Cell 5 runs all Tasks 1–6 experiments with real LLMs and writes the unedited log to `logs/servicemate_runs.jsonl`.
   - Cell 6 generates exact Markdown report tables (`reports/generated_tables.md`) and PNG charts (`reports/charts/*.png`).

### Option B: Terminal CLI Setup
```bash
# 1. Install dependencies (core only, <1 min). Add the GPU extras ONLY for local HuggingFace inference:
pip install -r requirements.txt
# pip install -r requirements-gpu.txt   # torch + transformers + bitsandbytes (several GB; only for local inference)

# 2. Configure environment (copy template and add ONLY your chosen provider key)
cp .env.example .env
# Edit .env (recommended: SERVICEMATE_PROVIDER=gemini with a paid AI Studio key, ~$0.50 per full run;
# OR local inference on a CUDA GPU or Apple Silicon: SERVICEMATE_PROVIDER=huggingface)

# 3. Verify environment & run offline invariant tests
python3 scripts/preflight.py
python3 -m unittest tests/test_suite.py -v

# 4. Launch the primary web UI (Streamlit)
streamlit run src/ui/streamlit_app.py
# On a JupyterLab host such as BITS Prayogshala, open it through the Jupyter proxy at `/proxy/8501/`:
# streamlit run src/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true

# 5. Secondary terminal CLI (for quick debugging)
python3 -m src.ui.cli --account ACC-1001 --member M-1001-A --date 2026-11-15 --reset-db

# 6. Run full reproducible experiment suite (Tasks 1–6) -> unedited JSONL log
python3 -m experiments.run_all_experiments --clean-log
#    Each task is isolated; a failure is recorded and the run continues. Re-run one task after a fix:
#    python3 -m experiments.run_all_experiments --only task3
#    Offline dry run with scripted outputs (never submit; must use scratch paths):
#    python3 -m experiments.run_all_experiments --provider mock --allow-mock --log-path /tmp/mock_runs.jsonl --results-path /tmp/mock_results.json
#    python3 scripts/analyze_logs.py --log /tmp/mock_runs.jsonl --results /tmp/mock_results.json --out-dir /tmp/mock_reports

# 7. Generate exact tables & charts from the unedited log
python3 scripts/analyze_logs.py
```

---

## 2. LLM Configuration

The final runs were made with hosted Gemini models ; the same commands work on any Linux or macOS machine with Python 3.10+. `src/llm/client.py` supports all options below via `.env`. A full experiment run (Tasks 1–6) is ~300 LLM calls / ~400K tokens; the client retries 429/5xx with exponential backoff.

| Option | Provider (`SERVICEMATE_PROVIDER`) | Primary Model | Secondary Model | Estimated Cost (All Tasks 1–6, one run) | Best When |
|---|---|---|---|---|---|
| **1 (Recommended)** | `gemini` | `gemini-3.8-flash` | `gemini-3.5-flash-lite` | **~$0.50** with `GEMINI_REASONING_EFFORT=low` (paid Tier 1 key from AI Studio) | Outbound HTTPS works; strong JSON reliability. Free tier daily caps are too small for the full suite |
| **2** | `groq` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` | **~$0.10** paid (free tier: 1,000 req/day, 200K tokens/day per model — not enough for one full run) | Outbound HTTPS works; fastest inference. (Groq retired `llama-3.3-70b-versatile` / `llama-3.1-8b-instant` on 2026-08-16) |
| **3** | `huggingface` | `Qwen/Qwen2.5-14B-Instruct` | `Qwen/Qwen2.5-7B-Instruct` | **$0.00 API** (local inference; needs a CUDA GPU with 24 GB or more, or Apple Silicon; ~25 GB download) | No outbound access to hosted APIs |
| **4** | `openai` | `gpt-4o-mini` | `gpt-4.1-nano` | **~$0.10** | You already have OpenAI credit |

> **Note:** `--provider mock` exists strictly for fast offline unit testing (`tests/test_suite.py`); its outputs are scripted and must never appear in the submitted log. Always run the final graded experiments (`--clean-log`) with **real LLMs** (Options 1–4 above). Model IDs and prices change every few months — confirm both in the provider console before the final run.

---

## 3. Repository Structure & 4-Member Ownership

| Member | Owned Area | Key Files | Experiments Owned | Reviews |
|---|---|---|---|---|
| **2023aa05481@wilp.bits-pilani.ac.in** | Core Architecture, Prompts & Validation (Tasks 1 & 2) | `prompts/*`, `src/llm/client.py`, `src/validation/schemas.py`, `src/validation/output_validator.py` | `exp_task1_lifecycle.py`, `exp_task2_prompting.py` | Member 2's PR |
| **Member 2** | Database, Tools, ReAct Loop & Baseline (Task 3) | `src/db/*`, `src/tools/library_tools.py`, `src/agent/react_loop.py`, `src/agent/baseline.py` | `exp_task3_react.py` | Member 3's PR |
| **Member 3** | State, Short/Long-Term Memory, Privacy & V18 Family Challenge (Tasks 4 & 6a) | `src/state/conversation_state.py`, `src/memory/*` | `exp_task4_memory.py`, `exp_task6_challenge.py` (6a) | Member 4's PR |
| **Member 4** | Router, Orchestrator, Grounding Guard, Model Eval, Logging & UI (Tasks 5, 6b, 7) | `src/config.py`, `src/utils/logger.py`, `src/agent/router.py`, `src/agent/conversation_manager.py`, `src/validation/grounding_verifier.py`, `src/ui/*`, `tests/*`, `scripts/*` | `exp_task5_models.py`, `run_all_experiments.py` | Member 1's PR |
