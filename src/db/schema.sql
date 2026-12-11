-- ServiceMate Library Services Database Schema (Group 125, Variant V18)
-- Supports Shared Family Accounts (Special Challenge #3) with strict shared vs private isolation.

PRAGMA foreign_keys = ON;

-- 1. Shared Family Accounts (holds ONLY family-wide shared attributes)
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    family_name TEXT NOT NULL,
    plan_tier TEXT NOT NULL,                 -- e.g., Family Plus, Family Standard, Family Basic
    shared_address TEXT NOT NULL,
    home_branch TEXT NOT NULL,
    shared_loan_limit INTEGER NOT NULL DEFAULT 8,
    created_date TEXT NOT NULL
);

-- 2. Individual Family Members under a shared account
CREATE TABLE IF NOT EXISTS family_members (
    member_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('primary', 'member')),
    pin_last4 TEXT NOT NULL,                 -- Synthetic verification PIN for profile switching
    created_date TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

-- 3. Library Book Catalog
CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY,
    isbn TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    genre TEXT NOT NULL,
    format TEXT NOT NULL,                    -- Hardcover, Paperback, Large Print, Audiobook, Reference
    branch TEXT NOT NULL,
    shelf_location TEXT NOT NULL,
    copies_total INTEGER NOT NULL,
    copies_available INTEGER NOT NULL,
    reference_only INTEGER NOT NULL DEFAULT 0, -- 1 = cannot be reserved or borrowed
    hold_queue_count INTEGER NOT NULL DEFAULT 0
);

-- 4. Active & Past Loans (strictly owned by a single member_id)
CREATE TABLE IF NOT EXISTS loans (
    loan_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    checkout_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    renewals_used INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('active', 'returned', 'overdue')),
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (member_id) REFERENCES family_members(member_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id)
);

-- 5. Book Reservations (strictly owned by a single member_id)
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    reserved_date TEXT NOT NULL,
    pickup_deadline TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active', 'cancelled', 'fulfilled')),
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (member_id) REFERENCES family_members(member_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id)
);

-- 6. Member Fines (strictly scoped to member_id)
CREATE TABLE IF NOT EXISTS fines (
    fine_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    loan_id TEXT,
    amount_usd REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('unpaid', 'paid', 'waived')),
    issued_date TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (member_id) REFERENCES family_members(member_id)
);

-- 7. Pending Confirmations (persisted in SQLite so interrupted tasks survive process restart!)
CREATE TABLE IF NOT EXISTS pending_actions (
    action_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    tool_args_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'confirmed', 'cancelled', 'executed')),
    created_at TEXT NOT NULL
);

-- 8. Idempotency Ledger (prevents duplicate mutations on repeated/retried requests)
CREATE TABLE IF NOT EXISTS idempotency_keys (
    idempotency_key TEXT PRIMARY KEY,
    tool_name TEXT NOT NULL,
    account_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 9. External Conversation State (kept outside LLM; supports crash/restart recovery)
CREATE TABLE IF NOT EXISTS conversation_states (
    session_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    active_member_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 10. Long-Term Semantic Memory (V18: scope='shared' has member_id=NULL; scope='private' has member_id set)
CREATE TABLE IF NOT EXISTS semantic_memories (
    memory_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT,                          -- NULL when scope='shared'; non-NULL when scope='private'
    scope TEXT NOT NULL CHECK(scope IN ('shared', 'private')),
    fact_key TEXT NOT NULL,
    fact_value TEXT NOT NULL,
    consent_granted INTEGER NOT NULL DEFAULT 1,
    created_date TEXT NOT NULL,
    updated_date TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

-- 11. Long-Term Episodic Memory (dated events/summaries, strictly private per member unless shared event)
CREATE TABLE IF NOT EXISTS episodic_memories (
    episode_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    member_id TEXT,
    scope TEXT NOT NULL CHECK(scope IN ('shared', 'private')),
    session_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    summary TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    importance REAL NOT NULL DEFAULT 0.5
);
