"""Primary Streamlit Web UI for ServiceMate Library Services (Group 125, Variant V18).

Clean customer-facing Library Service Desk by default, with an optional
`Inspector Mode` toggle (OFF by default) for demonstrating internal agent
lifecycle traces, V18 shared vs private memory isolation, SQLite DB updates,
and PII-redacted logs during evaluation and demo recordings.

Launch locally:
  .venv/bin/streamlit run src/ui/streamlit_app.py

On a JupyterLab host (e.g. BITS Prayogshala), open through the Jupyter proxy at `/proxy/8501/`:
  streamlit run src/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # type: ignore

from src.agent.conversation_manager import ConversationManager
from src.config import get_settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger


st.set_page_config(
    page_title="ServiceMate — Civic Library Desk",
    page_icon="📚",
    layout="wide",
)

settings = get_settings()
db = LibraryDatabase(settings.db_path)
db.ensure_seeded()

# Initialize UI session state
if "session_id" not in st.session_state:
    st.session_state.session_id = f"desk-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prev_member" not in st.session_state:
    st.session_state.prev_member = "M-1001-A"

# ---------------------------------------------------------------------------
# Sidebar: Minimal Patron Controls + Optional Inspector Toggle (OFF by default)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 Civic Library Desk")
    st.caption("ServiceMate Assistant • Family Account Portal")
    st.divider()

    st.subheader("Active Patron Profile")
    accounts = db.query_all("SELECT account_id, family_name, plan_tier FROM accounts ORDER BY account_id")
    acc_labels = {a["account_id"]: f"{a['family_name']} ({a['plan_tier']})" for a in accounts}
    selected_acc = st.selectbox("Family Account", list(acc_labels.keys()), format_func=lambda x: acc_labels[x])

    members = db.query_all(
        "SELECT member_id, full_name, role FROM family_members WHERE account_id = ? ORDER BY role DESC, full_name ASC",
        (selected_acc,),
    )
    mem_labels = {m["member_id"]: m["full_name"] for m in members}
    selected_mem = st.selectbox("Member", list(mem_labels.keys()), format_func=lambda x: mem_labels[x])

    # V18 Shared Family Account safeguard: clear previous member's private chat view on profile switch.
    # A NEW session_id is required: ConversationStateStore.load_or_create() restores the active member
    # from SQLite by session_id, so keeping the old id would silently keep acting as the previous member.
    if selected_mem != st.session_state.prev_member:
        st.session_state.prev_member = selected_mem
        st.session_state.messages = []
        st.session_state.session_id = f"desk-{uuid.uuid4().hex[:8]}"
        st.toast(f"Switched profile to {mem_labels[selected_mem]}. New session started; previous private chat cleared.")

    st.divider()
    session_date = st.text_input(
        "Visit Date (YYYY-MM-DD)",
        value=settings.default_session_date,
        help="Change date to test multi-session memory across different visits.",
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("New Chat", use_container_width=True):
            st.session_state.session_id = f"desk-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.rerun()
    with col_s2:
        if st.button("Reload Session", use_container_width=True, help="Simulates restarting the app while keeping SQLite state & memory"):
            st.session_state.messages = []
            st.toast("Session reloaded from saved database state.")
            st.rerun()

    st.divider()
    inspector_mode = st.toggle(
        "Inspector Mode",
        value=False,
        help="Turn ON during evaluation or demo recording to inspect ReAct traces, V18 memory isolation, SQLite DB, and redacted logs.",
    )

    with st.expander("Advanced Settings", expanded=False):
        st.text_input("Session ID", key="session_id")
        single_model_mode = st.checkbox(
            "Single-Model Mode (local HuggingFace on a memory-limited machine)",
            value=(settings.provider == "huggingface"),
        )
        st.caption(f"Provider: `{settings.provider}` | Model: `{settings.model_primary}`")
        if st.button("Reset Library Database", use_container_width=True):
            db.reset_and_seed()
            st.session_state.session_id = f"desk-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.success("Database reset to initial synthetic seed.")
            st.rerun()


@st.cache_resource
def _get_manager(provider: str, primary: str, secondary: str, single_model: bool) -> ConversationManager:
    s = get_settings()
    s.provider = provider
    s.model_primary = primary
    s.model_secondary = secondary
    database = LibraryDatabase(s.db_path)
    database.ensure_seeded()
    log = StructuredLogger(s.log_path)
    log.set_experiment_tag("streamlit_ui")
    return ConversationManager(
        db=database,
        settings=s,
        logger=log,
        optimization_enabled=True,
        model_override=primary if single_model else None,
    )


mgr = _get_manager(settings.provider, settings.model_primary, settings.model_secondary, single_model_mode)


def _render_chat_panel() -> None:
    first_name = mem_labels[selected_mem].split()[0]
    st.subheader(f"Welcome, {first_name}")
    st.caption(f"{acc_labels[selected_acc]} • Active Member: {mem_labels[selected_mem]} ({selected_mem}) • Date: {session_date}")

    # Clean greeting when chat is empty
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                f"Hello {first_name}! I'm **ServiceMate**, your Civic Library assistant. "
                "I can help you search the catalog, reserve books, renew loans, cancel reservations, "
                "check fines, or manage your family account and personal preferences. How can I help today?"
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if inspector_mode and msg.get("meta"):
                st.caption(msg["meta"])
            if inspector_mode and msg.get("trace"):
                with st.expander("Lifecycle Trace (Understand → Plan → Act → Observe → Verify)"):
                    st.json(msg["trace"])

    if prompt := st.chat_input("Type your library request..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking library records..."):
                res = mgr.handle_turn(
                    session_id=st.session_state.session_id,
                    account_id=selected_acc,
                    member_id=selected_mem,
                    user_message=prompt,
                    session_date=session_date,
                )
            st.markdown(res.response)
            grounded_label = (
                "Grounded"
                if (res.grounding_report is None or res.grounding_report.grounded)
                else "Grounding Guard Intercepted"
            )
            meta_line = f"Pattern: `{res.pattern_used}` | Tokens: `{res.total_tokens}` | {grounded_label}"
            trace_payload = {
                "pattern": res.pattern_used,
                "total_tokens": res.total_tokens,
                "lifecycle": res.lifecycle_trace,
                "state_diff": res.state_diff,
            }
            if inspector_mode:
                st.caption(meta_line)
                with st.expander("Lifecycle Trace (Understand → Plan → Act → Observe → Verify)"):
                    st.json(trace_payload)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res.response,
                "meta": meta_line,
                "trace": trace_payload,
            }
        )
        st.rerun()


def _render_inspector_panel() -> None:
    st.subheader("Inspector Panel")
    tab_mem, tab_db, tab_state, tab_log = st.tabs(["V18 Memory", "Live DB", "State", "Log Tail"])

    with tab_mem:
        mem_info = mgr.ltm.get_all_visible_memories(selected_acc, selected_mem)
        st.markdown("**Shared Family Facts** *(visible to all members on account)*")
        if mem_info["shared_semantic"]:
            for m in mem_info["shared_semantic"]:
                st.success(f"**{m['fact_key']}**: {m['fact_value']} *(updated {m['updated_date']})*")
        else:
            st.write("_(None)_")

        st.markdown(f"**Private Facts** *(visible ONLY to `{selected_mem}`)*")
        if mem_info["private_semantic"]:
            for m in mem_info["private_semantic"]:
                st.info(f"**{m['fact_key']}**: {m['fact_value']} *(updated {m['updated_date']})*")
        else:
            st.write("_(No private preferences stored)_")

        st.markdown(f"**Private Episodic History** *(visible ONLY to `{selected_mem}`)*")
        if mem_info["episodic"]:
            for ep in mem_info["episodic"][:6]:
                st.write(f"- `[{ep['event_date']}]` {ep['summary']}")
        else:
            st.write("_(No past events recorded)_")

    with tab_db:
        st.markdown("**Active Reservations (Current Member)**")
        res_rows = db.query_all(
            """SELECT r.reservation_id, r.book_id, b.title, r.pickup_deadline, r.status
               FROM reservations r JOIN books b ON r.book_id = b.book_id
               WHERE r.account_id = ? AND r.member_id = ? ORDER BY r.reservation_id DESC""",
            (selected_acc, selected_mem),
        )
        st.dataframe(res_rows, use_container_width=True)

        st.markdown("**Active Loans (Current Member)**")
        loan_rows = db.query_all(
            """SELECT l.loan_id, l.book_id, b.title, l.due_date, l.renewals_used, l.status
               FROM loans l JOIN books b ON l.book_id = b.book_id
               WHERE l.account_id = ? AND l.member_id = ? ORDER BY l.due_date ASC""",
            (selected_acc, selected_mem),
        )
        st.dataframe(loan_rows, use_container_width=True)

        st.markdown("**Pending Confirmations (SQLite)**")
        pend_rows = db.query_all(
            "SELECT action_id, tool_name, status, summary_text FROM pending_actions WHERE session_id = ? ORDER BY created_at DESC LIMIT 5",
            (st.session_state.session_id,),
        )
        st.dataframe(pend_rows, use_container_width=True)

    with tab_state:
        st_row = db.query_one(
            "SELECT state_json FROM conversation_states WHERE session_id = ?",
            (st.session_state.session_id,),
        )
        if st_row:
            st.json(json.loads(st_row["state_json"]))
        else:
            st.info("Send a message to initialize external ConversationState in SQLite.")

    with tab_log:
        log_file = Path(settings.log_path)
        st.caption(f"Unedited JSONL tail: `{log_file}`")
        if log_file.exists():
            lines = log_file.read_text(encoding="utf-8").splitlines()[-8:]
            parsed = [json.loads(ln) for ln in lines if ln.strip()]
            st.json(parsed)
        else:
            st.info("No log events recorded yet.")


# ---------------------------------------------------------------------------
# Main Layout: Centered Clean Patron Desk by Default; Split View if Inspector ON
# ---------------------------------------------------------------------------
if inspector_mode:
    col_chat, col_inspect = st.columns([1.45, 1.0], gap="large")
    with col_chat:
        _render_chat_panel()
    with col_inspect:
        _render_inspector_panel()
else:
    _, col_center, _ = st.columns([0.5, 3.0, 0.5])
    with col_center:
        _render_chat_panel()
