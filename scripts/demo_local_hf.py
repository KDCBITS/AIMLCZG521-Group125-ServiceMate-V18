"""End-to-end smoke test for the local HuggingFace provider (Apple Silicon or a CUDA GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # type: ignore

from src.agent.conversation_manager import ConversationManager
from src.config import get_settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger


def main() -> None:
    settings = get_settings()
    print("=" * 72)
    print(f"ServiceMate V18 Local HuggingFace Demo")
    print(f"Provider: {settings.provider} | Primary: {settings.model_primary}")
    print(f"CUDA available: {torch.cuda.is_available()} | Apple MPS available: {torch.backends.mps.is_available()}")
    print("=" * 72)

    db = LibraryDatabase(settings.db_path)
    db.reset_and_seed()
    logger = StructuredLogger(settings.log_path)
    logger.set_experiment_tag("local_hf_smoke_demo")

    # Use primary model for all turns in this smoke test so we only download 1 model first
    mgr = ConversationManager(
        db=db,
        settings=settings,
        logger=logger,
        optimization_enabled=True,
        model_override=settings.model_primary,
    )

    session_id = "local-hf-demo-1"
    turns = [
        ("M-1001-A", "What are the library opening hours?"),
        ("M-1001-A", "Search for Foundation by Isaac Asimov and reserve it for me."),
        ("M-1001-A", "Yes, confirm."),
        ("M-1001-A", "Hi, this is Meera speaking now."),
        ("M-1001-B", "Cancel reservation RES-301."),
    ]

    for member_id, msg in turns:
        print(f"\n[USER ({member_id})]: {msg}")
        res = mgr.handle_turn(
            session_id=session_id,
            account_id="ACC-1001",
            member_id=member_id,
            user_message=msg,
            session_date="2026-11-15",
        )
        print(f"[SERVICEMATE | pattern={res.pattern_used} | tokens={res.total_tokens}]:\n{res.response}")
        if res.react_steps:
            for s in res.react_steps:
                print(f"   step {s.step_num}: action={s.action} args={s.action_input} ({s.latency_ms:.0f} ms)")

    print("\n" + "=" * 72)
    print(f"Smoke test complete. Log written to: {settings.log_path}")


if __name__ == "__main__":
    main()
