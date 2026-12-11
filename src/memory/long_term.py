"""Persistent Long-Term Memory Store (Semantic + Episodic) with Hybrid vs Recency Retrieval (Task 4c).

Features:
  - SQLite-backed persistence across fresh program restarts and different session dates.
  - Strict Shared vs Private family account partitioning (V18 Special Challenge #3).
  - Two retrieval ranking strategies for Task 4(c) evaluation:
      1. `recency`: Most recently updated/dated memories first.
      2. `hybrid`: Weighted combination of lexical TF-IDF relevance (0.55) +
         exponential time-decay recency (0.25) + importance/scope priority (0.20).
  - Clean Fact Update: Replaces/supersedes old fact values so stale values never resurface.
  - Complete Forget (`forget_fact`): Hard-deletes matching records across semantic_memories,
    episodic_memories, AND active ConversationState history so forgotten facts NEVER return.
"""
from __future__ import annotations

import json
import math
import re
import uuid
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from src.db.database import LibraryDatabase
from src.memory.family_access import FamilyAccessController
from src.state.conversation_state import ConversationState
from src.utils.logger import StructuredLogger


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "for", "of", "in", "on", "at",
    "my", "me", "i", "you", "do", "does", "what", "about", "please", "can", "and", "or",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _lexical_similarity(query: str, document: str) -> float:
    q_toks = set(_tokenize(query))
    d_toks = set(_tokenize(document))
    if not q_toks or not d_toks:
        return 0.0
    overlap = len(q_toks & d_toks)
    return overlap / math.sqrt(len(q_toks) * len(d_toks))


def _recency_score(event_date_str: str, current_date_str: str, half_life_days: float = 30.0) -> float:
    try:
        d1 = date.fromisoformat(event_date_str)
        d2 = date.fromisoformat(current_date_str)
        age = max(0, (d2 - d1).days)
    except ValueError:
        age = 0
    return math.exp(-math.log(2) * age / half_life_days)


class LongTermMemoryStore:
    """SQLite-persisted Semantic & Episodic Memory with Shared/Private family isolation."""

    def __init__(self, db: LibraryDatabase, logger: StructuredLogger) -> None:
        self.db = db
        self.logger = logger

    def upsert_semantic_fact(
        self,
        *,
        account_id: str,
        member_id: str,
        fact_key: str,
        fact_value: str,
        session_date: str,
        consent_granted: bool = True,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stores or updates a semantic fact; automatically classifies shared vs private scope."""
        scope = FamilyAccessController.classify_fact_scope(fact_key)
        scoped_member_id = None if scope == "shared" else member_id

        with self.db.connect() as conn:
            if scope == "shared":
                existing = conn.execute(
                    """SELECT memory_id, fact_value FROM semantic_memories
                       WHERE account_id = ? AND scope = 'shared' AND fact_key = ? AND is_active = 1""",
                    (account_id, fact_key),
                ).fetchone()
            else:
                existing = conn.execute(
                    """SELECT memory_id, fact_value FROM semantic_memories
                       WHERE account_id = ? AND member_id = ? AND scope = 'private' AND fact_key = ? AND is_active = 1""",
                    (account_id, scoped_member_id, fact_key),
                ).fetchone()

            if existing:
                old_val = existing["fact_value"]
                conn.execute(
                    """UPDATE semantic_memories
                       SET fact_value = ?, updated_date = ?, consent_granted = ?
                       WHERE memory_id = ?""",
                    (fact_value, session_date, 1 if consent_granted else 0, existing["memory_id"]),
                )
                action = "updated"
                mem_id = existing["memory_id"]
            else:
                old_val = None
                mem_id = f"MEM-{scope[:2].upper()}-{uuid.uuid4().hex[:6].upper()}"
                conn.execute(
                    """INSERT INTO semantic_memories
                       (memory_id, account_id, member_id, scope, fact_key, fact_value, consent_granted, created_date, updated_date, is_active)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
                    (
                        mem_id,
                        account_id,
                        scoped_member_id,
                        scope,
                        fact_key,
                        fact_value,
                        1 if consent_granted else 0,
                        session_date,
                        session_date,
                    ),
                )
                action = "created"

        self.logger.log_event(
            "memory_op",
            {"op": f"semantic_{action}", "memory_id": mem_id, "scope": scope, "fact_key": fact_key},
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
        )
        return {"memory_id": mem_id, "action": action, "scope": scope, "fact_key": fact_key, "old_value": old_val, "new_value": fact_value}

    def add_episode(
        self,
        *,
        account_id: str,
        member_id: str,
        session_id: str,
        event_date: str,
        summary: str,
        tags: Optional[List[str]] = None,
        importance: float = 0.7,
        scope: str = "private",
    ) -> str:
        """Records a dated episodic memory strictly scoped to the active member (unless shared)."""
        episode_id = f"EP-{uuid.uuid4().hex[:8].upper()}"
        scoped_member_id = None if scope == "shared" else member_id
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO episodic_memories
                   (episode_id, account_id, member_id, scope, session_id, event_date, summary, tags_json, importance)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    episode_id,
                    account_id,
                    scoped_member_id,
                    scope,
                    session_id,
                    event_date,
                    summary,
                    json.dumps(tags or []),
                    float(importance),
                ),
            )
        self.logger.log_event(
            "memory_op",
            {"op": "episodic_add", "episode_id": episode_id, "scope": scope, "importance": importance},
            session_id=session_id,
            session_date=event_date,
            account_id=account_id,
            member_id=member_id,
        )
        return episode_id

    def get_all_visible_memories(self, account_id: str, member_id: str) -> Dict[str, List[Dict[str, Any]]]:
        """Returns only the shared family facts plus the active member's own private facts and episodes (V18 isolation)."""
        shared = self.db.query_all(
            """SELECT memory_id, scope, fact_key, fact_value, created_date, updated_date
               FROM semantic_memories
               WHERE account_id = ? AND scope = 'shared' AND is_active = 1
               ORDER BY fact_key ASC""",
            (account_id,),
        )
        private = self.db.query_all(
            """SELECT memory_id, scope, fact_key, fact_value, created_date, updated_date
               FROM semantic_memories
               WHERE account_id = ? AND scope = 'private' AND member_id = ? AND is_active = 1
               ORDER BY updated_date DESC, fact_key ASC""",
            (account_id, member_id),
        )
        episodes = self.db.query_all(
            """SELECT episode_id, scope, session_id, event_date, summary, tags_json, importance
               FROM episodic_memories
               WHERE account_id = ? AND (scope = 'shared' OR member_id = ?)
               ORDER BY event_date DESC, importance DESC""",
            (account_id, member_id),
        )
        return {"shared_semantic": shared, "private_semantic": private, "episodic": episodes}

    def retrieve_ranked(
        self,
        *,
        account_id: str,
        member_id: str,
        query: str,
        current_date: str,
        strategy: str = "hybrid",
        top_k: int = 6,
    ) -> List[Dict[str, Any]]:
        """Retrieves and ranks visible long-term memories using 'hybrid' or 'recency' strategy (Task 4c)."""
        visible = self.get_all_visible_memories(account_id, member_id)
        candidates: List[Dict[str, Any]] = []

        for m in visible["shared_semantic"] + visible["private_semantic"]:
            doc = f"{m['fact_key'].replace('_', ' ')} {m['fact_value']}"
            rel = _lexical_similarity(query, doc)
            rec = _recency_score(m["updated_date"], current_date)
            imp = 0.85 if m["scope"] == "private" else 0.75
            score = rec if strategy == "recency" else (0.55 * rel + 0.25 * rec + 0.20 * imp)
            candidates.append({
                "type": "semantic",
                "id": m["memory_id"],
                "scope": m["scope"],
                "date": m["updated_date"],
                "key": m["fact_key"],
                "text": f"[{m['scope'].upper()} FACT] {m['fact_key']}: {m['fact_value']} (updated {m['updated_date']})",
                "score": round(score, 4),
            })

        for ep in visible["episodic"]:
            doc = f"{ep['summary']} {ep['tags_json']}"
            rel = _lexical_similarity(query, doc)
            rec = _recency_score(ep["event_date"], current_date)
            imp = float(ep["importance"])
            score = rec if strategy == "recency" else (0.55 * rel + 0.25 * rec + 0.20 * imp)
            candidates.append({
                "type": "episodic",
                "id": ep["episode_id"],
                "scope": ep["scope"],
                "date": ep["event_date"],
                "key": "episode",
                "text": f"[{ep['scope'].upper()} EVENT {ep['event_date']}] {ep['summary']}",
                "score": round(score, 4),
            })

        candidates.sort(key=lambda x: (x["score"], x["date"]), reverse=True)
        return candidates[:top_k]

    def forget_fact(
        self,
        *,
        account_id: str,
        member_id: str,
        target: str,
        state: Optional[ConversationState] = None,
        session_id: Optional[str] = None,
        session_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Hard-deletes matching PRIVATE facts & episodes across ALL stores (never touches other members or shared plan)."""
        target_low = (target or "").strip().lower()
        target_tokens = set(_tokenize(target_low))

        deleted_semantic = 0
        deleted_episodic = 0
        scrubbed_history_turns = 0

        with self.db.connect() as conn:
            # 1. Hard-delete matching PRIVATE semantic memories only for this member_id
            sem_rows = conn.execute(
                """SELECT memory_id, fact_key, fact_value FROM semantic_memories
                   WHERE account_id = ? AND member_id = ? AND scope = 'private'""",
                (account_id, member_id),
            ).fetchall()
            for r in sem_rows:
                blob = f"{r['fact_key']} {r['fact_value']}".lower()
                match_all = target_low in ("all", "all_private", "everything")
                if match_all or (target_low and target_low in blob) or (target_tokens and target_tokens & set(_tokenize(blob))):
                    conn.execute("DELETE FROM semantic_memories WHERE memory_id = ?", (r["memory_id"],))
                    deleted_semantic += 1

            # 2. Hard-delete matching PRIVATE episodic memories only for this member_id
            ep_rows = conn.execute(
                """SELECT episode_id, summary, tags_json FROM episodic_memories
                   WHERE account_id = ? AND member_id = ? AND scope = 'private'""",
                (account_id, member_id),
            ).fetchall()
            for r in ep_rows:
                blob = f"{r['summary']} {r['tags_json']}".lower()
                match_all = target_low in ("all", "all_private", "everything")
                if match_all or (target_low and target_low in blob) or (target_tokens and target_tokens & set(_tokenize(blob))):
                    conn.execute("DELETE FROM episodic_memories WHERE episode_id = ?", (r["episode_id"],))
                    deleted_episodic += 1

        # 3. Also purge mentions from active in-session short-term history & rolling summary.
        if state is not None:
            new_hist = []
            for m in state.history:
                m_low = m["content"].lower()
                if target_low in ("all", "all_private", "everything") or (target_low and target_low in m_low) or (
                    target_tokens and target_tokens & set(_tokenize(m_low))
                ):
                    scrubbed_history_turns += 1
                else:
                    new_hist.append(m)
            state.history = new_hist
            if state.rolling_summary and (
                target_low in ("all", "all_private", "everything")
                or (target_low and target_low in state.rolling_summary.lower())
                or (target_tokens and target_tokens & set(_tokenize(state.rolling_summary.lower())))
            ):
                state.rolling_summary = ""

        self.logger.log_event(
            "memory_op",
            {
                "op": "forget_complete",
                "deleted_semantic": deleted_semantic,
                "deleted_episodic": deleted_episodic,
                "scrubbed_history_msgs": scrubbed_history_turns,
            },
            session_id=session_id,
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
        )
        return {
            "deleted_semantic": deleted_semantic,
            "deleted_episodic": deleted_episodic,
            "scrubbed_history_msgs": scrubbed_history_turns,
            "total_removed": deleted_semantic + deleted_episodic + scrubbed_history_turns,
        }
