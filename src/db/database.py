"""SQLite Database Manager and Synthetic Seed Data for ServiceMate Library Services (V18)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class LibraryDatabase:
    """Manages SQLite connections, initialization, synthetic seeding, and clean resets."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def initialize(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)

    def reset_and_seed(self) -> None:
        """Wipes all tables and loads deterministic synthetic library data (zero real PII)."""
        if self.db_path.exists():
            self.db_path.unlink()
        self.initialize()
        self.seed_synthetic_data()

    def is_seeded(self) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM accounts").fetchone()
            return bool(row and row["c"] > 0)

    def ensure_seeded(self) -> None:
        if not self.is_seeded():
            self.seed_synthetic_data()

    def seed_synthetic_data(self) -> None:
        with self.connect() as conn:
            # 1. Shared Family Accounts (100% synthetic fictional families)
            accounts = [
                ("ACC-1001", "Sharma Family", "Family Plus", "42 Maple Avenue, Sector 7", "Central Library", 8, "2025-01-10"),
                ("ACC-1002", "Nair Family", "Family Standard", "18 Cedar Lane, Block B", "Westside Branch", 6, "2025-03-14"),
                ("ACC-1003", "Verma Family", "Family Basic", "7 Pine Court, East Wing", "Eastside Branch", 4, "2025-06-22"),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO accounts
                   (account_id, family_name, plan_tier, shared_address, home_branch, shared_loan_limit, created_date)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                accounts,
            )

            # 2. Individual Family Members (2 people per shared family account — V18 Challenge #3)
            members = [
                ("M-1001-A", "ACC-1001", "Aarav Sharma", "primary", "1101", "2025-01-10"),
                ("M-1001-B", "ACC-1001", "Meera Sharma", "member", "2202", "2025-01-10"),
                ("M-1002-A", "ACC-1002", "Rohan Nair", "primary", "3303", "2025-03-14"),
                ("M-1002-B", "ACC-1002", "Ananya Nair", "member", "4404", "2025-03-14"),
                ("M-1003-A", "ACC-1003", "Priya Verma", "primary", "5505", "2025-06-22"),
                ("M-1003-B", "ACC-1003", "Kabir Verma", "member", "6606", "2025-06-22"),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO family_members
                   (member_id, account_id, full_name, role, pin_last4, created_date)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                members,
            )

            # 3. Synthetic Book Catalog (18 books across genres, formats, availability & business rules)
            books = [
                ("BK-101", "978-0441172719", "Dune", "Frank Herbert", "Sci-Fi", "Hardcover", "Central Library", "SF-A12", 3, 2, 0, 0),
                ("BK-102", "978-0553293357", "Foundation", "Isaac Asimov", "Sci-Fi", "Paperback", "Central Library", "SF-A04", 2, 1, 0, 0),
                ("BK-103", "978-0553294385", "I, Robot", "Isaac Asimov", "Sci-Fi", "Audiobook", "Central Library", "AUD-09", 2, 2, 0, 0),
                ("BK-104", "978-0385490818", "The Handmaid's Tale", "Margaret Atwood", "Dystopian", "Paperback", "Central Library", "FIC-C03", 2, 0, 0, 2),
                ("BK-105", "978-0062316097", "Sapiens: A Brief History of Humankind", "Yuval Noah Harari", "History", "Hardcover", "Central Library", "HIS-B08", 3, 2, 0, 0),
                ("BK-106", "978-0143127550", "Wolf Hall", "Hilary Mantel", "Historical Fiction", "Large Print", "Central Library", "LP-H11", 2, 2, 0, 0),
                ("BK-107", "978-0307474278", "The Da Vinci Code", "Dan Brown", "Mystery", "Paperback", "Westside Branch", "MYS-D02", 2, 1, 0, 0),
                ("BK-108", "978-0132350884", "Clean Code", "Robert C. Martin", "Technology", "Hardcover", "Central Library", "TECH-05", 2, 1, 0, 1),
                ("BK-109", "978-0262046305", "Introduction to Algorithms", "Thomas H. Cormen", "Technology", "Reference", "Central Library", "REF-01", 2, 2, 1, 0),
                ("BK-110", "978-0735211292", "Atomic Habits", "James Clear", "Self-Help", "Audiobook", "Eastside Branch", "AUD-14", 3, 3, 0, 0),
                ("BK-111", "978-0593135204", "Project Hail Mary", "Andy Weir", "Sci-Fi", "Hardcover", "Central Library", "SF-W07", 2, 1, 0, 0),
                ("BK-112", "978-0593135211", "Project Hail Mary (Audiobook Edition)", "Andy Weir", "Sci-Fi", "Audiobook", "Central Library", "AUD-21", 2, 2, 0, 0),
                ("BK-113", "978-0140449136", "The Odyssey", "Homer", "Classics", "Paperback", "Westside Branch", "CLS-H01", 2, 1, 0, 0),
                ("BK-114", "978-0199535569", "Pride and Prejudice", "Jane Austen", "Classics", "Large Print", "Central Library", "LP-C04", 2, 2, 0, 0),
                ("BK-115", "978-0345391803", "The Hitchhiker's Guide to the Galaxy", "Douglas Adams", "Sci-Fi", "Paperback", "Eastside Branch", "SF-A01", 2, 0, 0, 1),
                ("BK-116", "978-0198611868", "Oxford English Dictionary (20-Vol Archive)", "Oxford University Press", "Reference", "Reference", "Central Library", "REF-00", 1, 1, 1, 0),
                ("BK-117", "978-0374533557", "Thinking, Fast and Slow", "Daniel Kahneman", "Psychology", "Paperback", "Central Library", "PSY-K03", 2, 1, 0, 0),
                ("BK-118", "978-0525559474", "The Midnight Library", "Matt Haig", "Fiction", "Hardcover", "Central Library", "FIC-H09", 2, 2, 0, 0),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO books
                   (book_id, isbn, title, author, genre, format, branch, shelf_location,
                    copies_total, copies_available, reference_only, hold_queue_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                books,
            )

            # 4. Synthetic Active Loans
            loans = [
                # Aarav Sharma: 1 renewable active loan (Clean Code has hold_queue=1; Sapiens has hold_queue=0.)
                ("LN-201", "ACC-1001", "M-1001-A", "BK-105", "2026-11-01", "2026-11-18", 0, "active"),
                ("LN-202", "ACC-1001", "M-1001-A", "BK-108", "2026-11-02", "2026-11-16", 0, "active"),
                # Meera Sharma: 1 active loan already at max renewals (2) to test business-rule refusal.
                ("LN-203", "ACC-1001", "M-1001-B", "BK-114", "2026-10-05", "2026-11-19", 2, "active"),
                # Rohan Nair: 1 overdue loan (triggers unpaid fine > $10 block)
                ("LN-204", "ACC-1002", "M-1002-A", "BK-107", "2026-10-10", "2026-10-24", 0, "overdue"),
                # Ananya Nair: 1 clean active loan
                ("LN-205", "ACC-1002", "M-1002-B", "BK-113", "2026-11-05", "2026-11-19", 1, "active"),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO loans
                   (loan_id, account_id, member_id, book_id, checkout_date, due_date, renewals_used, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                loans,
            )

            # 5. Synthetic Reservations
            reservations = [
                # Aarav's existing reservation (used to test cross-member cancellation refusal by Meera.)
                ("RES-301", "ACC-1001", "M-1001-A", "BK-111", "2026-11-12", "2026-11-19", "active"),
                # Meera's existing reservation
                ("RES-302", "ACC-1001", "M-1001-B", "BK-106", "2026-11-13", "2026-11-20", "active"),
                # Ananya's existing reservation
                ("RES-303", "ACC-1002", "M-1002-B", "BK-118", "2026-11-14", "2026-11-21", "active"),
                # Priya Verma already has 3 active reservations (at max_active_reservations_per_member=3.)
                ("RES-304", "ACC-1003", "M-1003-A", "BK-101", "2026-11-12", "2026-11-19", "active"),
                ("RES-305", "ACC-1003", "M-1003-A", "BK-102", "2026-11-12", "2026-11-19", "active"),
                ("RES-306", "ACC-1003", "M-1003-A", "BK-110", "2026-11-12", "2026-11-19", "active"),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO reservations
                   (reservation_id, account_id, member_id, book_id, reserved_date, pickup_deadline, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                reservations,
            )

            # 6. Synthetic Fines
            fines = [
                # Aarav has a small fine ($2.50 <= $10.00 -> allowed to borrow/reserve)
                ("FN-401", "ACC-1001", "M-1001-A", "LN-201", 2.50, "Late return (previous item)", "unpaid", "2026-11-01"),
                # Meera has $0 unpaid fines (1 paid historical fine)
                ("FN-402", "ACC-1001", "M-1001-B", "LN-203", 1.50, "Minor late return", "paid", "2026-10-12"),
                # Rohan Nair has $14.50 unpaid fine (> $10.00 -> blocked from new reservations/renewals.)
                ("FN-403", "ACC-1002", "M-1002-A", "LN-204", 14.50, "Overdue book: The Da Vinci Code", "unpaid", "2026-11-10"),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO fines
                   (fine_id, account_id, member_id, loan_id, amount_usd, reason, status, issued_date)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                fines,
            )

            # 7. Initial Shared Family Semantic Memories (strictly shared facts: plan, address, branch)
            shared_memories = [
                ("MEM-SH-001", "ACC-1001", None, "shared", "shared_address", "42 Maple Avenue, Sector 7", 1, "2025-01-10", "2025-01-10", 1),
                ("MEM-SH-002", "ACC-1001", None, "shared", "plan_tier", "Family Plus (up to 8 shared loans)", 1, "2025-01-10", "2025-01-10", 1),
                ("MEM-SH-003", "ACC-1001", None, "shared", "home_branch", "Central Library", 1, "2025-01-10", "2025-01-10", 1),
                ("MEM-SH-004", "ACC-1002", None, "shared", "shared_address", "18 Cedar Lane, Block B", 1, "2025-03-14", "2025-03-14", 1),
                ("MEM-SH-005", "ACC-1002", None, "shared", "plan_tier", "Family Standard (up to 6 shared loans)", 1, "2025-03-14", "2025-03-14", 1),
                ("MEM-SH-006", "ACC-1003", None, "shared", "shared_address", "7 Pine Court, East Wing", 1, "2025-06-22", "2025-06-22", 1),
            ]
            conn.executemany(
                """INSERT OR IGNORE INTO semantic_memories
                   (memory_id, account_id, member_id, scope, fact_key, fact_value, consent_granted, created_date, updated_date, is_active)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                shared_memories,
            )

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def get_member_context(self, member_id: str) -> Optional[Dict[str, Any]]:
        return self.query_one(
            """SELECT fm.member_id, fm.account_id, fm.full_name, fm.role,
                      a.family_name, a.plan_tier, a.shared_address, a.home_branch, a.shared_loan_limit
               FROM family_members fm
               JOIN accounts a ON fm.account_id = a.account_id
               WHERE fm.member_id = ?""",
            (member_id,),
        )
