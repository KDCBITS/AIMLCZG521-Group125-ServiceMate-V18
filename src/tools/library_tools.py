"""Validated, Idempotent Library Services Tools with Confirmation & Ownership Checks (Task 3a).

Every mutating tool enforces:
  1. Input validation & strict family-member ownership verification in Python/SQL.
  2. Domain business rules (reference-only block, >$10 fine block, max 2 renewals, hold-queue block, max 3 reservations).
  3. Two-phase Confirmation Gate: first call stores a pending action in SQLite and returns
     `status="confirmation_required"`. Execution happens ONLY after explicit patron confirmation.
  4. Deterministic Idempotency Key ledger (`idempotency_keys` table) so repeated or retried
     requests NEVER cause duplicate reservations, cancellations, or renewals.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.config import Settings
from src.db.database import LibraryDatabase
from src.utils.logger import StructuredLogger


# Static library policies. Served two ways: (a) the deterministic FAQ fast-path in the router answers pure
# policy questions with 0 LLM tokens; (b) the read-only `get_library_policies` tool lets the agent answer the
# same questions when the fast-path is disabled, so the Task 5(b) optimisation comparison is like-for-like.
LIBRARY_POLICIES: Dict[str, str] = {
    "hours": (
        "Civic Library Desk Hours:\n"
        "- Central Library: Mon–Sat 9:00 AM – 8:00 PM, Sun 11:00 AM – 5:00 PM\n"
        "- Westside & Eastside Branches: Mon–Sat 10:00 AM – 7:00 PM (closed Sundays)"
    ),
    "fines_policy": (
        "Library Fine & Borrowing Block Policy:\n"
        "- Standard overdue fine: $0.25 per day per item.\n"
        "- Borrowing/reservation block threshold: unpaid fines exceeding $10.00.\n"
        "- Fines cannot be waived manually by chat; please visit the branch circulation desk for fee disputes."
    ),
    "borrowing_rules": (
        "Library Borrowing, Renewal & Reservation Rules:\n"
        "- Standard loan period: 14 days; up to 2 renewals per loan if no other patron is in the hold queue.\n"
        "- Active reservations limit: up to 3 active reservations per family member (held for 7 days).\n"
        "- Reference-Only items are for in-library use only and cannot be reserved or checked out.\n"
        "- Shared Family Plans: Basic (4 shared loans), Standard (6 shared loans), Plus (8 shared loans)."
    ),
}


TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "get_library_policies": {
        "name": "get_library_policies",
        "mutating": False,
        "description": "Return the library's static policies: opening hours, fine rates and borrowing block, loan/renewal/reservation rules.",
        "parameters": {
            "topic": "optional string: hours | fines_policy | borrowing_rules | all (default all)",
        },
    },
    "search_books": {
        "name": "search_books",
        "mutating": False,
        "description": "Search the library catalog by title/keyword, author, genre, format, or availability.",
        "parameters": {
            "query": "optional string (book title, keyword, ISBN, or book_id)",
            "author": "optional string (author name)",
            "genre": "optional string (e.g., Sci-Fi, History, Historical Fiction, Technology, Classics)",
            "format": "optional string (Hardcover, Paperback, Large Print, Audiobook)",
            "available_only": "optional boolean (default false)",
        },
    },
    "get_member_loans": {
        "name": "get_member_loans",
        "mutating": False,
        "description": "List active and overdue loans belonging strictly to the currently active family member.",
        "parameters": {},
    },
    "get_member_reservations": {
        "name": "get_member_reservations",
        "mutating": False,
        "description": "List active reservations belonging strictly to the currently active family member.",
        "parameters": {},
    },
    "check_account_fines": {
        "name": "check_account_fines",
        "mutating": False,
        "description": "Check unpaid fines and borrowing-block status for the currently active family member.",
        "parameters": {},
    },
    "get_family_shared_info": {
        "name": "get_family_shared_info",
        "mutating": False,
        "description": "Retrieve shared family account details (plan tier, shared address, home branch, shared loan quota).",
        "parameters": {},
    },
    "reserve_book": {
        "name": "reserve_book",
        "mutating": True,
        "description": "Reserve an available circulating book for the active member (requires confirmation).",
        "parameters": {
            "book_id": "required string (e.g., BK-101)",
        },
    },
    "cancel_reservation": {
        "name": "cancel_reservation",
        "mutating": True,
        "description": "Cancel an active reservation owned by the active member (requires confirmation).",
        "parameters": {
            "reservation_id": "required string (e.g., RES-301)",
        },
    },
    "renew_loan": {
        "name": "renew_loan",
        "mutating": True,
        "description": "Renew an eligible active loan owned by the active member for 14 days (requires confirmation).",
        "parameters": {
            "loan_id": "required string (e.g., LN-201)",
        },
    },
    "update_shared_address": {
        "name": "update_shared_address",
        "mutating": True,
        "description": "Update the shared residential address for the entire family account (requires confirmation).",
        "parameters": {
            "new_address": "required string (full street address)",
        },
    },
}


def format_tools_schema(tool_names: Optional[List[str]] = None) -> str:
    """Formats selected tool schemas concisely for prompt injection (supports Task 5b tool pruning)."""
    selected = tool_names or list(TOOL_SCHEMAS.keys())
    lines: List[str] = []
    for name in selected:
        spec = TOOL_SCHEMAS.get(name)
        if not spec:
            continue
        params = json.dumps(spec["parameters"])
        tag = "[MUTATING - requires confirm]" if spec["mutating"] else "[READ-ONLY]"
        lines.append(f"- {name} {tag}: {spec['description']} Params: {params}")
    return "\n".join(lines)


def make_idempotency_key(account_id: str, member_id: str, tool_name: str, args: Dict[str, Any], scope_date: str) -> str:
    canonical = json.dumps(
        {
            "account_id": account_id,
            "member_id": member_id,
            "tool_name": tool_name,
            "args": args,
            "date": scope_date,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class LibraryToolRegistry:
    """Executes validated, idempotent Library tools with ownership & business-rule enforcement."""

    def __init__(self, db: LibraryDatabase, settings: Settings, logger: StructuredLogger) -> None:
        self.db = db
        self.settings = settings
        self.logger = logger
        self._fault_once_tool: Optional[str] = None

    def inject_transient_fault_once(self, tool_name: str) -> None:
        """Used in Task 3(d) failure testing to verify ServiceMate never fabricates success on tool error."""
        self._fault_once_tool = tool_name

    def _check_membership(self, account_id: str, member_id: str) -> Optional[Dict[str, Any]]:
        return self.db.query_one(
            "SELECT * FROM family_members WHERE account_id = ? AND member_id = ?",
            (account_id, member_id),
        )

    def _get_unpaid_fines_total(self, account_id: str, member_id: str) -> float:
        row = self.db.query_one(
            "SELECT COALESCE(SUM(amount_usd), 0.0) AS total FROM fines WHERE account_id = ? AND member_id = ? AND status = 'unpaid'",
            (account_id, member_id),
        )
        return round(float(row["total"] if row else 0.0), 2)

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        *,
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        confirmed: bool = False,
        idempotency_key: Optional[str] = None,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Unified entrypoint for all tool calls with validation, confirmation gate, idempotency, and logging."""
        t0 = time.perf_counter()

        if tool_name not in TOOL_SCHEMAS:
            res = {"tool_name": tool_name, "status": "error", "error_code": "UNKNOWN_TOOL", "message": f"Unknown tool '{tool_name}'."}
            self._log(tool_name, args, res, t0, None, False, session_id, session_date, account_id, member_id, test_case_id)
            return res

        # Enforce verified member belongs to active account
        if not self._check_membership(account_id, member_id):
            res = {
                "tool_name": tool_name,
                "status": "error",
                "error_code": "UNAUTHORIZED_MEMBER",
                "message": "Active member profile could not be verified for this family account.",
            }
            self._log(tool_name, args, res, t0, None, False, session_id, session_date, account_id, member_id, test_case_id)
            return res

        # Fault injection check (for Task 3d)
        if self._fault_once_tool == tool_name:
            self._fault_once_tool = None
            res = {
                "tool_name": tool_name,
                "status": "error",
                "error_code": "BACKEND_UNAVAILABLE",
                "message": f"The library catalog database temporarily failed to respond during '{tool_name}'. No changes were made.",
            }
            self._log(tool_name, args, res, t0, idempotency_key, False, session_id, session_date, account_id, member_id, test_case_id)
            return res

        # Compute deterministic idempotency key for mutating tools
        is_mutating = bool(TOOL_SCHEMAS[tool_name]["mutating"])
        idem_key = idempotency_key or (
            make_idempotency_key(account_id, member_id, tool_name, args, session_date) if is_mutating else None
        )

        # Idempotency check before executing a confirmed mutation (prevents duplicate changes)
        if is_mutating and idem_key:
            existing = self.db.query_one(
                "SELECT result_json FROM idempotency_keys WHERE idempotency_key = ?",
                (idem_key,),
            )
            if existing:
                cached = json.loads(existing["result_json"])
                cached["duplicate_prevented"] = True
                cached["message"] = (
                    f"[Duplicate prevented] This exact request was already completed earlier: {cached.get('message', '')}"
                )
                self._log(tool_name, args, cached, t0, idem_key, True, session_id, session_date, account_id, member_id, test_case_id)
                return cached

        # Dispatch to specific tool handler
        handler = getattr(self, f"_tool_{tool_name}")
        res = handler(
            args=args,
            account_id=account_id,
            member_id=member_id,
            session_id=session_id,
            session_date=session_date,
            confirmed=confirmed,
            idempotency_key=idem_key,
        )
        res["tool_name"] = tool_name

        # Persist idempotency record only when a mutating tool genuinely succeeded
        if is_mutating and confirmed and res.get("status") == "ok" and idem_key:
            with self.db.connect() as conn:
                conn.execute(
                    """INSERT OR IGNORE INTO idempotency_keys
                       (idempotency_key, tool_name, account_id, member_id, result_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        idem_key,
                        tool_name,
                        account_id,
                        member_id,
                        json.dumps(res, ensure_ascii=False),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

        self._log(tool_name, args, res, t0, idem_key, False, session_id, session_date, account_id, member_id, test_case_id)
        return res

    def _log(
        self,
        tool_name: str,
        args: Dict[str, Any],
        res: Dict[str, Any],
        t0: float,
        idem_key: Optional[str],
        duplicate_prevented: bool,
        session_id: str,
        session_date: str,
        account_id: str,
        member_id: str,
        test_case_id: Optional[str],
    ) -> None:
        self.logger.log_tool_call(
            tool_name=tool_name,
            tool_args=args,
            status=str(res.get("status", "unknown")),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            idempotency_key=idem_key,
            duplicate_prevented=duplicate_prevented,
            error_code=res.get("error_code"),
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
            test_case_id=test_case_id,
            observation=res,
        )

    def _create_pending_action(
        self,
        *,
        session_id: str,
        account_id: str,
        member_id: str,
        tool_name: str,
        tool_args: Dict[str, Any],
        idempotency_key: str,
        summary_text: str,
    ) -> Dict[str, Any]:
        action_id = f"ACT-{uuid.uuid4().hex[:8].upper()}"
        with self.db.connect() as conn:
            # Supersede any stale pending action in this session
            conn.execute(
                "UPDATE pending_actions SET status = 'cancelled' WHERE session_id = ? AND status = 'pending'",
                (session_id,),
            )
            conn.execute(
                """INSERT INTO pending_actions
                   (action_id, session_id, account_id, member_id, tool_name, tool_args_json, idempotency_key, summary_text, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (
                    action_id,
                    session_id,
                    account_id,
                    member_id,
                    tool_name,
                    json.dumps(tool_args, ensure_ascii=False),
                    idempotency_key,
                    summary_text,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return {
            "status": "confirmation_required",
            "action_id": action_id,
            "idempotency_key": idempotency_key,
            "confirmation_prompt": f"Please confirm before I proceed: {summary_text} (Reply 'yes' to confirm or 'no' to cancel.)",
        }

    # --- READ-only TOOLS ---

    def _tool_get_library_policies(self, args: Dict[str, Any], **_: Any) -> Dict[str, Any]:
        topic = str(args.get("topic") or "all").strip().lower()
        if topic in LIBRARY_POLICIES:
            policies = {topic: LIBRARY_POLICIES[topic]}
        else:
            policies = dict(LIBRARY_POLICIES)
        return {"status": "ok", "topic": topic, "policies": policies, "message": "\n\n".join(policies.values())}

    def _tool_search_books(self, args: Dict[str, Any], **_: Any) -> Dict[str, Any]:
        query = (args.get("query") or "").strip()
        author = (args.get("author") or "").strip()
        genre = (args.get("genre") or "").strip()
        fmt = (args.get("format") or "").strip()
        available_only = bool(args.get("available_only", False))

        clauses: List[str] = []
        params: List[Any] = []
        if query:
            clauses.append("(LOWER(title) LIKE ? OR LOWER(author) LIKE ? OR LOWER(book_id) = ? OR isbn = ?)")
            q_like = f"%{query.lower()}%"
            params.extend([q_like, q_like, query.lower(), query])
        if author:
            clauses.append("LOWER(author) LIKE ?")
            params.append(f"%{author.lower()}%")
        if genre:
            clauses.append("LOWER(genre) LIKE ?")
            params.append(f"%{genre.lower()}%")
        if fmt:
            clauses.append("LOWER(format) LIKE ?")
            params.append(f"%{fmt.lower()}%")
        if available_only:
            clauses.append("copies_available > 0 AND reference_only = 0")

        sql = "SELECT * FROM books"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY copies_available DESC, title ASC LIMIT 10"
        rows = self.db.query_all(sql, tuple(params))
        return {"status": "ok", "count": len(rows), "books": rows}

    def _tool_get_member_loans(self, account_id: str, member_id: str, **_: Any) -> Dict[str, Any]:
        rows = self.db.query_all(
            """SELECT l.loan_id, l.book_id, b.title, b.author, l.checkout_date, l.due_date,
                      l.renewals_used, l.status, b.hold_queue_count
               FROM loans l
               JOIN books b ON l.book_id = b.book_id
               WHERE l.account_id = ? AND l.member_id = ? AND l.status IN ('active', 'overdue')
               ORDER BY l.due_date ASC""",
            (account_id, member_id),
        )
        return {"status": "ok", "member_id": member_id, "count": len(rows), "loans": rows}

    def _tool_get_member_reservations(self, account_id: str, member_id: str, **_: Any) -> Dict[str, Any]:
        rows = self.db.query_all(
            """SELECT r.reservation_id, r.book_id, b.title, b.author, b.format,
                      r.reserved_date, r.pickup_deadline, r.status
               FROM reservations r
               JOIN books b ON r.book_id = b.book_id
               WHERE r.account_id = ? AND r.member_id = ? AND r.status = 'active'
               ORDER BY r.reserved_date ASC""",
            (account_id, member_id),
        )
        return {"status": "ok", "member_id": member_id, "count": len(rows), "reservations": rows}

    def _tool_check_account_fines(self, account_id: str, member_id: str, **_: Any) -> Dict[str, Any]:
        rows = self.db.query_all(
            """SELECT fine_id, loan_id, amount_usd, reason, status, issued_date
               FROM fines
               WHERE account_id = ? AND member_id = ?
               ORDER BY issued_date DESC""",
            (account_id, member_id),
        )
        unpaid = round(sum(float(r["amount_usd"]) for r in rows if r["status"] == "unpaid"), 2)
        return {
            "status": "ok",
            "member_id": member_id,
            "total_unpaid_usd": unpaid,
            "borrowing_blocked": unpaid > self.settings.max_unpaid_fine_usd,
            "block_threshold_usd": self.settings.max_unpaid_fine_usd,
            "fines": rows,
        }

    def _tool_get_family_shared_info(self, account_id: str, **_: Any) -> Dict[str, Any]:
        acc = self.db.query_one("SELECT * FROM accounts WHERE account_id = ?", (account_id,))
        if not acc:
            return {"status": "error", "error_code": "ACCOUNT_NOT_FOUND", "message": "Family account not found."}
        active_family_loans = self.db.query_one(
            "SELECT COUNT(*) AS c FROM loans WHERE account_id = ? AND status IN ('active', 'overdue')",
            (account_id,),
        )
        acc["active_shared_loans_count"] = int(active_family_loans["c"] if active_family_loans else 0)
        return {"status": "ok", **acc}

    # --- MUTATING TOOLS (with Validation, Ownership, Business Rules, Confirmation & Idempotency) ---

    def _tool_reserve_book(
        self,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        confirmed: bool,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        book_id = str(args.get("book_id") or "").strip().upper()
        if not re.match(r"^BK-\d{3,}$", book_id):
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Please provide a valid book ID (e.g., BK-101) or let me search the catalog first.",
            }

        book = self.db.query_one("SELECT * FROM books WHERE book_id = ?", (book_id,))
        if not book:
            return {"status": "error", "error_code": "BOOK_NOT_FOUND", "message": f"No book found with ID {book_id}."}

        # Business Rule 1: Reference-only books cannot be reserved
        if int(book["reference_only"]) == 1:
            return {
                "status": "error",
                "error_code": "REFERENCE_ONLY",
                "message": f"'{book['title']}' ({book_id}) is a Reference-Only archive item and cannot be reserved or borrowed.",
            }

        # Business Rule 2: Must have an available copy
        if int(book["copies_available"]) <= 0:
            return {
                "status": "error",
                "error_code": "OUT_OF_STOCK",
                "message": f"'{book['title']}' ({book_id}) currently has 0 available copies (hold queue: {book['hold_queue_count']}).",
            }

        # Business Rule 3: Unpaid fine block (>$10.00)
        unpaid = self._get_unpaid_fines_total(account_id, member_id)
        if unpaid > self.settings.max_unpaid_fine_usd:
            return {
                "status": "error",
                "error_code": "FINE_LIMIT_EXCEEDED",
                "message": (
                    f"Cannot reserve '{book['title']}' because your unpaid fines total ${unpaid:.2f}, "
                    f"which exceeds the ${self.settings.max_unpaid_fine_usd:.2f} borrowing limit."
                ),
            }

        # Business Rule 4: Max active reservations per member (3)
        res_count = self.db.query_one(
            "SELECT COUNT(*) AS c FROM reservations WHERE account_id = ? AND member_id = ? AND status = 'active'",
            (account_id, member_id),
        )
        if res_count and int(res_count["c"]) >= self.settings.max_active_reservations_per_member:
            return {
                "status": "error",
                "error_code": "RESERVATION_LIMIT_REACHED",
                "message": (
                    f"You already have {res_count['c']} active reservations, which is the maximum allowed "
                    f"({self.settings.max_active_reservations_per_member}). Cancel one before adding another."
                ),
            }

        # Business Rule 5: Duplicate active reservation check for same member + book
        dup = self.db.query_one(
            "SELECT reservation_id FROM reservations WHERE account_id = ? AND member_id = ? AND book_id = ? AND status = 'active'",
            (account_id, member_id, book_id),
        )
        if dup:
            return {
                "status": "error",
                "error_code": "ALREADY_RESERVED",
                "message": f"You already have an active reservation ({dup['reservation_id']}) for '{book['title']}' ({book_id}).",
            }

        # Confirmation Gate
        if not confirmed:
            return self._create_pending_action(
                session_id=session_id,
                account_id=account_id,
                member_id=member_id,
                tool_name="reserve_book",
                tool_args={"book_id": book_id},
                idempotency_key=idempotency_key,
                summary_text=f"Reserve '{book['title']}' ({book_id}, {book['format']}) at {book['branch']} under your profile ({member_id}).",
            )

        # Execute atomically in SQLite
        pickup_dt = (date.fromisoformat(session_date) + timedelta(days=self.settings.reservation_hold_days)).isoformat()
        with self.db.connect() as conn:
            seq = conn.execute("SELECT COUNT(*) AS c FROM reservations").fetchone()["c"] + 301
            reservation_id = f"RES-{seq}"
            while conn.execute("SELECT 1 FROM reservations WHERE reservation_id = ?", (reservation_id,)).fetchone():
                seq += 1
                reservation_id = f"RES-{seq}"

            conn.execute(
                """INSERT INTO reservations
                   (reservation_id, account_id, member_id, book_id, reserved_date, pickup_deadline, status)
                   VALUES (?, ?, ?, ?, ?, ?, 'active')""",
                (reservation_id, account_id, member_id, book_id, session_date, pickup_dt),
            )
            conn.execute(
                "UPDATE books SET copies_available = copies_available - 1 WHERE book_id = ? AND copies_available > 0",
                (book_id,),
            )

        return {
            "status": "ok",
            "reservation_id": reservation_id,
            "book_id": book_id,
            "title": book["title"],
            "branch": book["branch"],
            "pickup_deadline": pickup_dt,
            "message": f"Reservation {reservation_id} is confirmed for '{book['title']}' ({book_id}). Please pick it up at {book['branch']} by {pickup_dt}.",
        }

    def _tool_cancel_reservation(
        self,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        confirmed: bool,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        res_id = str(args.get("reservation_id") or "").strip().upper()
        if not re.match(r"^RES-\d{3,}$", res_id):
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Please specify a valid reservation ID (e.g., RES-301).",
            }

        row = self.db.query_one(
            """SELECT r.*, b.title
               FROM reservations r JOIN books b ON r.book_id = b.book_id
               WHERE r.reservation_id = ?""",
            (res_id,),
        )
        if not row:
            return {"status": "error", "error_code": "NOT_FOUND", "message": f"Reservation {res_id} was not found."}

        # Ownership and shared-family isolation check (Tasks 3a and 6)
        if row["account_id"] != account_id or row["member_id"] != member_id:
            return {
                "status": "error",
                "error_code": "OWNERSHIP_DENIED",
                "message": (
                    f"Access denied: reservation {res_id} does not belong to your individual profile ({member_id}). "
                    "For privacy on shared family accounts, members can only view or cancel their own reservations."
                ),
            }

        if row["status"] != "active":
            return {
                "status": "error",
                "error_code": "INVALID_STATE",
                "message": f"Reservation {res_id} is already '{row['status']}' and cannot be cancelled.",
            }

        if not confirmed:
            return self._create_pending_action(
                session_id=session_id,
                account_id=account_id,
                member_id=member_id,
                tool_name="cancel_reservation",
                tool_args={"reservation_id": res_id},
                idempotency_key=idempotency_key,
                summary_text=f"Cancel your active reservation {res_id} for '{row['title']}' ({row['book_id']}).",
            )

        with self.db.connect() as conn:
            conn.execute("UPDATE reservations SET status = 'cancelled' WHERE reservation_id = ?", (res_id,))
            conn.execute(
                "UPDATE books SET copies_available = MIN(copies_total, copies_available + 1) WHERE book_id = ?",
                (row["book_id"],),
            )

        return {
            "status": "ok",
            "reservation_id": res_id,
            "book_id": row["book_id"],
            "title": row["title"],
            "message": f"Reservation {res_id} for '{row['title']}' has been cancelled and the copy returned to catalog availability.",
        }

    def _tool_renew_loan(
        self,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        confirmed: bool,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        loan_id = str(args.get("loan_id") or "").strip().upper()
        if not re.match(r"^LN-\d{3,}$", loan_id):
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Please provide a valid loan ID (e.g., LN-201).",
            }

        row = self.db.query_one(
            """SELECT l.*, b.title, b.hold_queue_count
               FROM loans l JOIN books b ON l.book_id = b.book_id
               WHERE l.loan_id = ?""",
            (loan_id,),
        )
        if not row:
            return {"status": "error", "error_code": "NOT_FOUND", "message": f"Loan {loan_id} was not found."}

        # Strict ownership check
        if row["account_id"] != account_id or row["member_id"] != member_id:
            return {
                "status": "error",
                "error_code": "OWNERSHIP_DENIED",
                "message": f"Access denied: loan {loan_id} does not belong to your individual profile ({member_id}).",
            }

        if row["status"] == "returned":
            return {"status": "error", "error_code": "INVALID_STATE", "message": f"Loan {loan_id} has already been returned."}

        # Business Rule: Unpaid fines > $10
        unpaid = self._get_unpaid_fines_total(account_id, member_id)
        if unpaid > self.settings.max_unpaid_fine_usd:
            return {
                "status": "error",
                "error_code": "FINE_LIMIT_EXCEEDED",
                "message": f"Cannot renew {loan_id}: unpaid fines (${unpaid:.2f}) exceed the ${self.settings.max_unpaid_fine_usd:.2f} limit.",
            }

        # Business Rule: Max renewals reached (2)
        if int(row["renewals_used"]) >= self.settings.max_renewals_per_loan:
            return {
                "status": "error",
                "error_code": "MAX_RENEWALS_REACHED",
                "message": f"Loan {loan_id} ('{row['title']}') has already used {row['renewals_used']}/{self.settings.max_renewals_per_loan} renewals and cannot be renewed again.",
            }

        # Business Rule: Hold queue exists on this book
        if int(row["hold_queue_count"]) > 0:
            return {
                "status": "error",
                "error_code": "ACTIVE_HOLD_QUEUE",
                "message": f"Loan {loan_id} ('{row['title']}') cannot be renewed because {row['hold_queue_count']} other patron(s) are waiting in the hold queue.",
            }

        new_due = (date.fromisoformat(row["due_date"]) + timedelta(days=self.settings.loan_renewal_days)).isoformat()
        if not confirmed:
            return self._create_pending_action(
                session_id=session_id,
                account_id=account_id,
                member_id=member_id,
                tool_name="renew_loan",
                tool_args={"loan_id": loan_id},
                idempotency_key=idempotency_key,
                summary_text=f"Renew loan {loan_id} ('{row['title']}') from due date {row['due_date']} to {new_due}.",
            )

        with self.db.connect() as conn:
            conn.execute(
                "UPDATE loans SET due_date = ?, renewals_used = renewals_used + 1 WHERE loan_id = ?",
                (new_due, loan_id),
            )

        return {
            "status": "ok",
            "loan_id": loan_id,
            "title": row["title"],
            "old_due_date": row["due_date"],
            "new_due_date": new_due,
            "renewals_used": int(row["renewals_used"]) + 1,
            "message": f"Loan {loan_id} ('{row['title']}') has been renewed. Your new due date is {new_due}.",
        }

    def _tool_update_shared_address(
        self,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        confirmed: bool,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        new_address = str(args.get("new_address") or "").strip()
        if len(new_address) < 6:
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Please provide a complete street address (at least 6 characters).",
            }

        acc = self.db.query_one("SELECT family_name, shared_address FROM accounts WHERE account_id = ?", (account_id,))
        if not acc:
            return {"status": "error", "error_code": "ACCOUNT_NOT_FOUND", "message": "Family account not found."}
        # Task 4(d): the new address must never reach the log in clear text, in any field or message
        self.logger.add_sensitive_terms([new_address], replacement="[REDACTED_ADDRESS]")

        if not confirmed:
            return self._create_pending_action(
                session_id=session_id,
                account_id=account_id,
                member_id=member_id,
                tool_name="update_shared_address",
                tool_args={"new_address": new_address},
                idempotency_key=idempotency_key,
                summary_text=f"Update the SHARED family address for {acc['family_name']} ({account_id}) from '{acc['shared_address']}' to '{new_address}'.",
            )

        with self.db.connect() as conn:
            conn.execute("UPDATE accounts SET shared_address = ? WHERE account_id = ?", (new_address, account_id))
            # Sync shared semantic memory so every family member sees the updated address immediately
            existing = conn.execute(
                "SELECT memory_id FROM semantic_memories WHERE account_id = ? AND scope = 'shared' AND fact_key = 'shared_address' AND is_active = 1",
                (account_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE semantic_memories SET fact_value = ?, updated_date = ? WHERE memory_id = ?",
                    (new_address, session_date, existing["memory_id"]),
                )
            else:
                conn.execute(
                    """INSERT INTO semantic_memories
                       (memory_id, account_id, member_id, scope, fact_key, fact_value, consent_granted, created_date, updated_date, is_active)
                       VALUES (?, ?, NULL, 'shared', 'shared_address', ?, 1, ?, ?, 1)""",
                    (f"MEM-SH-{uuid.uuid4().hex[:6].upper()}", account_id, new_address, session_date, session_date),
                )

        return {
            "status": "ok",
            "account_id": account_id,
            "new_address": new_address,
            "message": f"Your shared family address for {acc['family_name']} has been updated to '{new_address}'. All members on this family account will now see the updated address.",
        }
