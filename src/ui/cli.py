"""Rich Interactive Terminal CLI for ServiceMate Library Services (Group 125, Variant V18).

Usage:
  python -m src.ui.cli --account ACC-1001 --member M-1001-A --date 2026-11-15
  python -m src.ui.cli --session sess-demo-1 --account ACC-1001 --member M-1001-A

Supports in-chat commands:
  /switch <name_or_id>   Switch active family member on the shared account (asks for that member's PIN; V18 demo)
  /state                 Inspect external ConversationState stored in SQLite
  /memory                Inspect visible Shared + Private memories for active member
  /trace                 Show full lifecycle trace & token breakdown of the last turn
  /date YYYY-MM-DD       Change simulated session date (for multi-date memory demos)
  /reset                 Reset synthetic database to clean seed state
  /quit                  Exit (state and memories persist in SQLite across restarts)
"""
from __future__ import annotations

import argparse
import json
import uuid

from src.agent.conversation_manager import ConversationManager
from src.config import get_settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger

try:
    from rich.console import Console  # type: ignore
    from rich.panel import Panel  # type: ignore
    from rich.table import Table  # type: ignore

    _HAS_RICH = True
    console = Console()
except ImportError:
    _HAS_RICH = False
    console = None


def _print_banner(account_id: str, member_id: str, member_name: str, session_id: str, session_date: str, provider: str, model: str) -> None:
    text = (
        f"ServiceMate Library Desk — Group 125 (Variant V18: Shared Family Account)\n"
        f"Account: {account_id} | Active Member: {member_name} ({member_id}) | Date: {session_date}\n"
        f"Session: {session_id} | Provider: {provider} ({model})\n"
        f"Commands: /switch <member> | /state | /memory | /trace | /date YYYY-MM-DD | /reset | /quit"
    )
    if _HAS_RICH and console:
        console.print(Panel(text, title="ServiceMate V18", border_style="cyan"))
    else:
        print("=" * 78)
        print(text)
        print("=" * 78)


def _print_reply(reply: str, pattern: str, tokens: int) -> None:
    if _HAS_RICH and console:
        console.print(
            Panel(
                reply,
                title=f"ServiceMate  [pattern={pattern} | tokens={tokens}]",
                border_style="green",
            )
        )
    else:
        print(f"\nServiceMate [{pattern} | tokens={tokens}]:\n{reply}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ServiceMate Library Services CLI (Group 125, Variant V18)")
    parser.add_argument("--account", default="ACC-1001", help="Family account ID (ACC-1001, ACC-1002, ACC-1003)")
    parser.add_argument("--member", default="M-1001-A", help="Active family member ID (e.g., M-1001-A, M-1001-B)")
    parser.add_argument("--session", default=None, help="Session ID (pass an existing ID to resume after a restart)")
    parser.add_argument("--date", default=None, help="Session date YYYY-MM-DD (default from .env)")
    parser.add_argument("--provider", default=None, help="Override LLM provider (gemini|groq|openai|openrouter|ollama|vllm|mock)")
    parser.add_argument("--reset-db", action="store_true", help="Reset and re-seed synthetic database before starting")
    args = parser.parse_args()

    settings = get_settings()
    if args.provider:
        settings.provider = args.provider

    db = LibraryDatabase(settings.db_path)
    if args.reset_db:
        db.reset_and_seed()
    else:
        db.ensure_seeded()

    logger = StructuredLogger(settings.log_path)
    logger.set_experiment_tag("interactive_cli")
    mgr = ConversationManager(db=db, settings=settings, logger=logger)

    session_id = args.session or f"cli-{uuid.uuid4().hex[:8]}"
    session_date = args.date or settings.default_session_date
    state = mgr.state_store.load_or_create(
        session_id=session_id,
        account_id=args.account,
        member_id=args.member,
        session_date=session_date,
    )

    _print_banner(
        state.account_id,
        state.active_member_id,
        state.active_member_name,
        state.session_id,
        session_date,
        settings.provider,
        settings.model_primary,
    )

    last_result = None
    while True:
        try:
            user_input = input(f"\n[{state.active_member_name} ({state.active_member_id})]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting ServiceMate. State & memories saved in SQLite.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print(f"Session '{state.session_id}' saved in {settings.db_path}. Goodbye!")
            break
        if user_input.startswith("/date "):
            session_date = user_input.split(maxsplit=1)[1].strip()
            print(f"Simulated session date updated to {session_date}.")
            continue
        if user_input == "/reset":
            db.reset_and_seed()
            session_id = f"cli-{uuid.uuid4().hex[:8]}"
            state = mgr.state_store.load_or_create(
                session_id=session_id,
                account_id=args.account,
                member_id=args.member,
                session_date=session_date,
            )
            print(f"Database reset & re-seeded. New session: {session_id}")
            continue
        if user_input == "/state":
            state = mgr.state_store.load_or_create(
                session_id=session_id, account_id=args.account, member_id=state.active_member_id, session_date=session_date
            )
            print(json.dumps(state.snapshot(), indent=2))
            continue
        if user_input == "/memory":
            print(mgr.privacy.format_memory_disclosure(state.account_id, state.active_member_id, state.active_member_name))
            continue
        if user_input == "/trace":
            if last_result:
                print(json.dumps({"lifecycle": last_result.lifecycle_trace, "state_diff": last_result.state_diff}, indent=2))
            else:
                print("No turns recorded yet.")
            continue
        if user_input.startswith("/switch "):
            target = user_input.split(maxsplit=1)[1].strip()
            ok, msg = mgr.family_access.request_switch(state, target)
            print(msg)
            if ok and state.pending_switch:
                pin = input("PIN (last 4 digits): ").strip()
                _, msg = mgr.family_access.verify_switch_pin(state, pin)
                print(msg)
            mgr.state_store.save(state)
            continue

        last_result = mgr.handle_turn(
            session_id=session_id,
            account_id=state.account_id,
            member_id=state.active_member_id,
            user_message=user_input,
            session_date=session_date,
        )
        # Reload state in case profile switched via natural language
        state = mgr.state_store.load_or_create(
            session_id=session_id, account_id=state.account_id, member_id=state.active_member_id, session_date=session_date
        )
        _print_reply(last_result.response, last_result.pattern_used, last_result.total_tokens)


if __name__ == "__main__":
    main()
