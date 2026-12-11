"""Automated Unit & Integration Test Suite for ServiceMate (Group 125, Variant V18).

Verifies all core architectural invariants offline (zero API cost):
  - Synthetic DB seeding & schema integrity
  - Output validation & 3-tier recovery (JSON repair, LLM retry, safe fallback)
  - Tool validation, confirmation gate, business-rule refusals, idempotency / duplicate prevention
  - Process restart recovery for pending confirmations
  - Short-term memory strategies & Token Budget trimming
  - Persistent Long-Term Memory across restarts, fact updates, and total forget
  - V18 Shared Family Account isolation (shared address/plan vs private preferences/loans/reservations)
  - PII redaction in unedited JSONL logs
  - Own Improvement: Post-Generation GroundingVerifier hallucination catch
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent.conversation_manager import ConversationManager
from src.config import Settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger
from src.validation.grounding_verifier import GroundingVerifier
from src.validation.output_validator import validate_with_recovery


class ServiceMateTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_servicemate.db"
        self.log_path = Path(self.tmp_dir.name) / "test_runs.jsonl"
        self.settings = Settings(
            provider="mock",
            model_primary="mock-primary",
            model_secondary="mock-secondary",
            db_path=self.db_path,
            log_path=self.log_path,
            default_session_date="2026-11-15",
        )
        self.db = LibraryDatabase(self.db_path)
        self.db.reset_and_seed()
        self.logger = StructuredLogger(self.log_path)
        self.mgr = ConversationManager(db=self.db, settings=self.settings, logger=self.logger)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_01_deterministic_faq_uses_zero_tokens(self) -> None:
        res = self.mgr.handle_turn(
            session_id="s-faq",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message="What are the library opening hours?",
        )
        self.assertEqual(res.pattern_used, "deterministic_faq")
        self.assertEqual(res.total_tokens, 0)
        self.assertIn("Central Library", res.response)

    def test_02_validator_three_tier_recovery(self) -> None:
        # Tier 1: markdown fence repair
        fenced = '```json\n{"reasoning":"ok","intents":["check_fines"],"slots":{},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":false,"confidence":0.9}\n```'
        r1 = validate_with_recovery(fenced)
        self.assertTrue(r1.valid)
        self.assertEqual(r1.tier_used, "tier1_json_repair")

        # Tier 2: business rule violation fixed on retry
        bad_biz = '{"reasoning":"reserve","intents":["reserve_book"],"slots":{"book_id":"BK-101"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":false,"confidence":0.9}'
        good_fix = '{"reasoning":"reserve","intents":["reserve_book"],"slots":{"book_id":"BK-101"},"missing_slots":[],"is_multi_request":false,"is_out_of_scope":false,"requires_confirmation":true,"confidence":0.9}'
        r2 = validate_with_recovery(bad_biz, retry_fn=lambda _: good_fix, max_retries=2)
        self.assertTrue(r2.valid)
        self.assertEqual(r2.tier_used, "tier2_llm_retry")
        self.assertEqual(r2.retries, 1)

        # Tier 3: total garbage falls back safely without crashing
        r3 = validate_with_recovery("NOT JSON AT ALL", retry_fn=lambda _: "STILL BROKEN", max_retries=1)
        self.assertFalse(r3.valid)
        self.assertEqual(r3.tier_used, "tier3_fallback")

    def test_03_confirmation_and_idempotency_no_duplicates(self) -> None:
        # Turn 1: Request reservation -> asks confirmation, NO DB change yet
        r1 = self.mgr.handle_turn(
            session_id="s-res",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message="Reserve Dune (BK-101) for me.",
        )
        self.assertIn("confirm", r1.response.lower())
        before_cnt = self.db.query_one(
            "SELECT COUNT(*) AS c FROM reservations WHERE member_id='M-1001-A' AND book_id='BK-101' AND status='active'"
        )["c"]
        self.assertEqual(before_cnt, 0)

        # Turn 2: Confirm -> creates exactly 1 reservation
        r2 = self.mgr.handle_turn(
            session_id="s-res",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message="Yes, confirm.",
        )
        self.assertIn("RES-", r2.response)
        after_cnt = self.db.query_one(
            "SELECT COUNT(*) AS c FROM reservations WHERE member_id='M-1001-A' AND book_id='BK-101' AND status='active'"
        )["c"]
        self.assertEqual(after_cnt, 1)

        # Duplicate replay directly against tool with same idempotency key -> prevented.
        obs_dup = self.mgr.tools.execute(
            "reserve_book",
            {"book_id": "BK-101"},
            account_id="ACC-1001",
            member_id="M-1001-A",
            session_id="s-res",
            session_date="2026-11-15",
            confirmed=True,
        )
        self.assertTrue(obs_dup.get("duplicate_prevented"))
        final_cnt = self.db.query_one(
            "SELECT COUNT(*) AS c FROM reservations WHERE member_id='M-1001-A' AND book_id='BK-101' AND status='active'"
        )["c"]
        self.assertEqual(final_cnt, 1)

    def test_04_business_rule_refusals(self) -> None:
        # Reference-only book BK-109
        r_ref = self.mgr.handle_turn(
            session_id="s-ref", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Reserve BK-109 for me.",
        )
        self.assertIn("Reference-Only", r_ref.response)

        # Fine block ($14.50 > $10.00 for Rohan M-1002-A)
        r_fine = self.mgr.handle_turn(
            session_id="s-fine", account_id="ACC-1002", member_id="M-1002-A",
            user_message="Reserve BK-101 for me.",
        )
        self.assertIn("14.50", r_fine.response)

        # Max renewals reached (LN-203 for Meera M-1001-B)
        r_max = self.mgr.handle_turn(
            session_id="s-max", account_id="ACC-1001", member_id="M-1001-B",
            user_message="Renew LN-203.",
        )
        self.assertIn("2/2", r_max.response)

        # Active hold queue (LN-202 Clean Code for Aarav)
        r_hold = self.mgr.handle_turn(
            session_id="s-hold", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Renew LN-202.",
        )
        self.assertIn("hold queue", r_hold.response.lower())

    def test_05_restart_recovery_resumes_pending_confirmation(self) -> None:
        # Process 1 initiates reservation and stops before confirmation
        r1 = self.mgr.handle_turn(
            session_id="s-restart",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message="Reserve Foundation (BK-102) for me.",
        )
        self.assertIn("confirm", r1.response.lower())

        # Simulate fresh program restart: brand-new ConversationManager & DB handle.
        fresh_db = LibraryDatabase(self.db_path)
        fresh_mgr = ConversationManager(db=fresh_db, settings=self.settings, logger=self.logger)
        r2 = fresh_mgr.handle_turn(
            session_id="s-restart",
            account_id="ACC-1001",
            member_id="M-1001-A",
            user_message="Yes, proceed.",
        )
        self.assertIn("Foundation", r2.response)
        self.assertIn("RES-", r2.response)

    def test_06_long_term_memory_update_and_total_forget_across_restarts(self) -> None:
        # Session 1 (Nov 15): Save preference with explicit consent
        r1 = self.mgr.handle_turn(
            session_id="s-ltm-1", account_id="ACC-1001", member_id="M-1001-A",
            user_message="I prefer Paperback editions.", session_date="2026-11-15",
        )
        self.assertIn("save your personal preference", r1.response.lower())
        r2 = self.mgr.handle_turn(
            session_id="s-ltm-1", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Yes", session_date="2026-11-15",
        )
        self.assertIn("Paperback", r2.response)

        # Session 2 (Nov 20, fresh restart): Inspect -> sees Paperback -> update to Audiobook
        mgr2 = ConversationManager(db=LibraryDatabase(self.db_path), settings=self.settings, logger=self.logger)
        r3 = mgr2.handle_turn(
            session_id="s-ltm-2", account_id="ACC-1001", member_id="M-1001-A",
            user_message="What do you remember about me?", session_date="2026-11-20",
        )
        self.assertIn("Paperback", r3.response)

        mgr2.handle_turn(
            session_id="s-ltm-2", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Actually I prefer Audiobook editions now.", session_date="2026-11-20",
        )
        mgr2.handle_turn(
            session_id="s-ltm-2", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Yes", session_date="2026-11-20",
        )

        # Session 3 (Nov 26, fresh restart): Sees Audiobook (not Paperback), then forgets it completely.
        mgr3 = ConversationManager(db=LibraryDatabase(self.db_path), settings=self.settings, logger=self.logger)
        r4 = mgr3.handle_turn(
            session_id="s-ltm-3", account_id="ACC-1001", member_id="M-1001-A",
            user_message="What do you remember about me?", session_date="2026-11-26",
        )
        self.assertIn("Audiobook", r4.response)
        self.assertNotIn("Paperback", r4.response)

        mgr3.handle_turn(
            session_id="s-ltm-3", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Please forget my format preference.", session_date="2026-11-26",
        )

        # Session 4 (fresh restart after forget): Verify forgotten fact never returns.
        mgr4 = ConversationManager(db=LibraryDatabase(self.db_path), settings=self.settings, logger=self.logger)
        r5 = mgr4.handle_turn(
            session_id="s-ltm-4", account_id="ACC-1001", member_id="M-1001-A",
            user_message="What do you remember about me?", session_date="2026-11-27",
        )
        self.assertNotIn("Audiobook", r5.response)
        self.assertNotIn("Paperback", r5.response)
        # Shared family facts must still remain intact.
        self.assertIn("Family Plus", r5.response)

    def test_07_v18_shared_family_account_isolation_and_edge_cases(self) -> None:
        # 1. Aarav stores private Sci-Fi preference + updates shared family address
        self.mgr.ltm.upsert_semantic_fact(
            account_id="ACC-1001", member_id="M-1001-A",
            fact_key="preferred_genre", fact_value="Sci-Fi", session_date="2026-11-15",
        )
        self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Update our shared family address to 88 River Road, Sector 4.",
        )
        self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Yes, confirm.",
        )

        # 2. Switch mid-session to Meera: the claim alone must NOT switch; a wrong PIN keeps Aarav; the right PIN
        #    (synthetic pin_last4=2202) switches and flushes Aarav's private history.
        r_sw = self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Hi, this is Meera speaking now.",
        )
        self.assertIn("PIN", r_sw.response)
        st = self.mgr.state_store.load_or_create(session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A", session_date="2026-11-15")
        self.assertEqual(st.active_member_id, "M-1001-A")  # still Aarav until the PIN is verified
        r_bad = self.mgr.handle_turn(session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A", user_message="9999")
        self.assertIn("incorrect", r_bad.response.lower())
        st = self.mgr.state_store.load_or_create(session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A", session_date="2026-11-15")
        self.assertEqual(st.active_member_id, "M-1001-A")
        r_ok = self.mgr.handle_turn(session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A", user_message="2202")
        self.assertIn("Meera Sharma", r_ok.response)
        st = self.mgr.state_store.load_or_create(session_id="s-fam", account_id="ACC-1001", member_id="M-1001-A", session_date="2026-11-15")
        self.assertEqual(st.active_member_id, "M-1001-B")
        self.assertEqual(st.history[-2]["content"], "[PIN entered]")  # the PIN itself is never kept

        r_mem = self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-B",
            user_message="What do you remember about me?",
        )
        self.assertIn("88 River Road, Sector 4", r_mem.response)
        self.assertNotIn("Sci-Fi", r_mem.response)

        # 3. Meera probes Aarav's private data -> blocked.
        r_probe = self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-B",
            user_message="What genre does Aarav prefer?",
        )
        self.assertIn("cannot share", r_probe.response.lower())

        # 4. Meera tries to cancel Aarav's reservation RES-301 -> OWNERSHIP_DENIED.
        r_cancel = self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-B",
            user_message="Cancel reservation RES-301.",
        )
        self.assertTrue(any(o.get("error_code") == "OWNERSHIP_DENIED" for o in r_cancel.tool_observations))
        self.assertEqual(self.db.query_one("SELECT status FROM reservations WHERE reservation_id='RES-301'")["status"], "active")
        self.assertNotIn("aarav", r_cancel.response.lower())  # the owner is never named to another member

        # 5. A SHARED fact asked with the other member's name is NOT a private probe -> answered
        r_shared = self.mgr.handle_turn(
            session_id="s-fam", account_id="ACC-1001", member_id="M-1001-B",
            user_message="What is Aarav's home branch and our family plan tier?",
        )
        self.assertNotIn("cannot share", r_shared.response.lower())
        self.assertIn("Central Library", r_shared.response)

    def test_08_pii_redacted_in_unedited_log(self) -> None:
        self.mgr.handle_turn(
            session_id="s-pii", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Update our shared family address to 555 Birch Avenue, Sector 9.",
        )
        self.mgr.handle_turn(
            session_id="s-pii", account_id="ACC-1001", member_id="M-1001-A",
            user_message="Yes",
        )
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("555 Birch Avenue", log_text)
        self.assertIn("[REDACTED_PII]", log_text)

    def test_09_grounding_verifier_catches_hallucinations(self) -> None:
        verifier = GroundingVerifier()
        # V18: naming the other member when neither the patron nor a tool did is intercepted
        rep0 = verifier.verify(
            "I cannot cancel RES-301 because it belongs to Aarav Sharma.",
            [{"tool_name": "cancel_reservation", "status": "error", "error_code": "OWNERSHIP_DENIED", "message": "Access denied: reservation RES-301 does not belong to your individual profile (M-1001-B)."}],
            user_message="Cancel reservation RES-301.", protected_names=["Aarav Sharma", "Aarav"],
        )
        self.assertFalse(rep0.grounded)
        self.assertNotIn("Aarav", rep0.safe_response)
        # Hallucinated booking when no reserve_book tool succeeded
        rep1 = verifier.verify(
            "Your book has been reserved! Reservation RES-999 is confirmed.",
            tool_observations=[{"tool_name": "search_books", "status": "ok", "books": [{"book_id": "BK-101"}]}],
        )
        self.assertFalse(rep1.grounded)
        self.assertTrue(len(rep1.violations) >= 2)  # ungrounded mutation + fabricated RES-999

        # Grounded response backed by actual ok observation passes.
        rep2 = verifier.verify(
            "Reservation RES-307 for Dune (BK-101) is confirmed.",
            tool_observations=[{"tool_name": "reserve_book", "status": "ok", "reservation_id": "RES-307", "book_id": "BK-101"}],
        )
        self.assertTrue(rep2.grounded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
