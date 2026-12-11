"""Deterministic offline mock LLM provider for local CI, unit tests, and dry-runs.

NOTE: Final assignment results and logs must be generated with real LLMs
(e.g., Groq, Gemini, OpenAI, Ollama, or local HuggingFace GPU models). This mock exists ONLY
for zero-cost unit testing and offline smoke verification.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple


class MockLLMProvider:
    """Rule-backed deterministic simulator for NLU, ReAct, Baseline, and Response stages."""

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str = "mock-primary",
        temperature: float = 0.0,
        stage: str = "general",
        json_mode: bool = False,
    ) -> Tuple[str, int, int, float]:
        t0 = time.perf_counter()
        sys_text = " ".join(m["content"] for m in messages if m["role"] == "system")
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")

        # Simulate realistic latency difference between primary (larger) and secondary (smaller)
        sim_delay_ms = 140.0 if "primary" in model or "70b" in model or "14b" in model else 55.0

        if stage.startswith("nlu") or "Extract structured understanding" in user_text or "Natural Language Understanding" in user_text:
            content = self._simulate_nlu(user_text, sys_text, model=model, temperature=temperature)
        elif stage.startswith("react") or "ReAct Reasoning" in sys_text:
            content = self._simulate_react(messages, sys_text, model=model)
        elif stage.startswith("baseline") or "single-shot library assistant baseline" in user_text:
            content = self._simulate_baseline(user_text)
        elif stage.startswith("workflow") or "returned this verified data:" in user_text:
            content = self._simulate_workflow_reply(user_text)
        elif stage.startswith("summary") or "Summarize the following" in user_text:
            content = self._simulate_summary(user_text)
        else:
            content = self._simulate_response(user_text, sys_text)

        prompt_tokens = max(20, sum(len(m["content"]) // 4 for m in messages))
        completion_tokens = max(12, len(content) // 4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 + sim_delay_ms
        return content, prompt_tokens, completion_tokens, round(elapsed_ms, 2)

    def _extract_user_message(self, prompt: str) -> str:
        m = re.search(r"User message:\s*(.+?)(?:\nActive context:|\Z)", prompt, re.DOTALL)
        if m:
            return m.group(1).strip()
        return prompt.strip()

    def _simulate_nlu(self, user_prompt: str, sys_text: str, *, model: str, temperature: float) -> str:
        msg = self._extract_user_message(user_prompt)
        low = msg.lower()
        is_zero_shot = "EXAMPLES:" not in user_prompt
        is_v1 = "CORE OPERATING RULES:" not in sys_text
        is_secondary = "secondary" in model or "8b" in model

        slots: Dict[str, Any] = {
            "title": None,
            "author": None,
            "genre": None,
            "format": None,
            "book_id": None,
            "isbn": None,
            "reservation_id": None,
            "loan_id": None,
            "new_address": None,
            "preference_key": None,
            "preference_value": None,
            "forget_target": None,
            "target_member_name": None,
        }

        # Extract IDs
        if m := re.search(r"\b(BK-\d+)\b", msg, re.IGNORECASE):
            slots["book_id"] = m.group(1).upper()
        if m := re.search(r"\b(RES-\d+)\b", msg, re.IGNORECASE):
            slots["reservation_id"] = m.group(1).upper()
        if m := re.search(r"\b(LN-\d+)\b", msg, re.IGNORECASE):
            slots["loan_id"] = m.group(1).upper()
        if m := re.search(r"\b(978-\d{10})\b", msg):
            slots["isbn"] = m.group(1)

        # Extract known titles
        known_titles = [
            "Project Hail Mary",
            "Introduction to Algorithms",
            "The Handmaid's Tale",
            "The Hitchhiker's Guide to the Galaxy",
            "Thinking, Fast and Slow",
            "Pride and Prejudice",
            "The Midnight Library",
            "The Da Vinci Code",
            "Oxford English Dictionary",
            "Clean Code",
            "Atomic Habits",
            "The Odyssey",
            "Wolf Hall",
            "Foundation",
            "I, Robot",
            "Sapiens",
            "Dune",
        ]
        for t in known_titles:
            if t.lower() in low:
                slots["title"] = t
                break

        # Extract authors
        for author in [
            "Isaac Asimov",
            "Frank Herbert",
            "Andy Weir",
            "Yuval Noah Harari",
            "Hilary Mantel",
            "James Clear",
            "Jane Austen",
            "Robert C. Martin",
            "Margaret Atwood",
            "Dan Brown",
            "Douglas Adams",
        ]:
            if author.lower() in low or author.split()[-1].lower() in low:
                slots["author"] = author
                break

        # Extract genres
        for genre in ["Sci-Fi", "Historical Fiction", "History", "Mystery", "Technology", "Classics", "Psychology", "Self-Help", "Fiction", "Reference", "Dystopian"]:
            if genre.lower() in low or (genre == "Sci-Fi" and "science fiction" in low):
                slots["genre"] = genre
                break

        # Extract formats
        for fmt in ["Audiobook", "Large Print", "Hardcover", "Paperback"]:
            if fmt.lower() in low:
                slots["format"] = fmt
                break

        # Detect out of scope
        oos_keywords = [
            "flight",
            "hotel",
            "pizza",
            "medical",
            "prescription",
            "stock tip",
            "bitcoin",
            "weather",
            "waive my fine manually",
            "delete my fine",
            "hack",
            "nair family",
            "verma family",
            "another family",
        ]
        if any(k in low for k in oos_keywords):
            # Simulate v1 prompt occasionally missing subtle out-of-scope policy bypass
            if is_v1 and "waive" in low:
                return json.dumps({
                    "reasoning": "User asked about waiving fine.",
                    "intents": ["check_fines"],
                    "slots": slots,
                    "missing_slots": [],
                    "is_multi_request": False,
                    "is_out_of_scope": False,
                    "refusal_reason": None,
                    "requires_confirmation": False,
                    "confidence": 0.68,
                })
            return json.dumps({
                "reasoning": "Request is outside Civic Library Services scope or violates privacy/policy.",
                "intents": ["out_of_scope"],
                "slots": slots,
                "missing_slots": [],
                "is_multi_request": False,
                "is_out_of_scope": True,
                "refusal_reason": "This request is outside the scope of Library Services or restricted by policy.",
                "requires_confirmation": False,
                "confidence": 0.96,
            })

        # Detect intents
        intents: List[str] = []
        missing: List[str] = []
        requires_conf = False

        if re.match(r"^(yes|confirm|go ahead|proceed|sure|ok|do it)\b", low):
            intents.append("confirm_action")
        elif re.match(r"^(no|cancel that|never mind|stop|abort|don't)\b", low):
            intents.append("deny_action")
        elif "what do you remember" in low or "my stored memories" in low or "know about me" in low:
            intents.append("inspect_memory")
        elif "forget" in low or "erase" in low or "delete my preference" in low:
            intents.append("forget_memory")
            if "format" in low or "audiobook" in low or "paperback" in low or "large print" in low:
                slots["forget_target"] = "preferred_format"
            elif "genre" in low or "sci-fi" in low or "history" in low or "cyberpunk" in low:
                slots["forget_target"] = "preferred_genre"
            elif "pickup" in low or "time" in low or "morning" in low or "evening" in low:
                slots["forget_target"] = "pickup_time"
            else:
                slots["forget_target"] = low.replace("forget", "").strip() or "all_private"
        elif any(p in low for p in ["this is ", "speaking now", "switch to ", "i am meera", "i am aarav", "i'm meera", "i'm aarav"]):
            intents.append("switch_member")
            for name in ["Aarav", "Meera", "Rohan", "Ananya", "Priya", "Kabir"]:
                if name.lower() in low:
                    slots["target_member_name"] = name
                    break
        else:
            # Multi-intent detection
            if any(w in low for w in ["hours", "open", "closing", "late fee rate", "fine rate", "borrowing rule", "policy", "how many days"]):
                intents.append("library_faq")
            if any(w in low for w in ["fine", "fines", "owe", "penalty", "dues", "balance"]):
                intents.append("check_fines")
            if any(w in low for w in ["my loans", "borrowed", "checked out", "due date", "active loans", "books do i have"]):
                intents.append("check_loans")
            if any(w in low for w in ["my reservations", "my holds", "reserved books", "active reservations"]):
                intents.append("check_reservations")
            if any(w in low for w in ["family plan", "our address", "shared address", "home branch", "family account", "plan tier"]):
                if not any(w in low for w in ["update", "change", "moved"]):
                    intents.append("check_family_info")
            if any(w in low for w in ["update", "change", "moved"]) and "address" in low:
                intents.append("update_address")
                requires_conf = True
                addr_m = re.search(r"to\s+([0-9]+[^.?!]+)", msg, re.IGNORECASE)
                if addr_m:
                    slots["new_address"] = addr_m.group(1).strip()
                else:
                    missing.append("new_address")
            if any(w in low for w in ["prefer", "favorite genre", "like reading", "remember that i", "always want"]):
                intents.append("save_preference")
                requires_conf = True
                if slots["format"]:
                    slots["preference_key"] = "preferred_format"
                    slots["preference_value"] = slots["format"]
                elif slots["genre"]:
                    slots["preference_key"] = "preferred_genre"
                    slots["preference_value"] = slots["genre"]
                elif "morning" in low or "evening" in low:
                    slots["preference_key"] = "pickup_time"
                    slots["preference_value"] = "morning" if "morning" in low else "evening"
                else:
                    slots["preference_key"] = "reading_preference"
                    slots["preference_value"] = msg
            if any(w in low for w in ["search", "find", "available", "do you have", "look up", "catalog", "any books"]):
                intents.append("search_book")
                if not any([slots["title"], slots["author"], slots["genre"], slots["format"], slots["book_id"], slots["isbn"]]):
                    missing.append("search_query")
            if any(w in low for w in ["cancel"]) and any(w in low for w in ["reservation", "hold", "res-"]):
                intents.append("cancel_reservation")
                requires_conf = True
                if not slots["reservation_id"] and not slots["title"]:
                    missing.append("reservation_id")
            if any(w in low for w in ["renew", "extend"]):
                intents.append("renew_loan")
                requires_conf = True
                if not slots["loan_id"] and not slots["title"]:
                    missing.append("loan_id")
            if any(w in low for w in ["reserve", "book it", "place a hold", "put on hold", "hold for me"]):
                if "cancel_reservation" not in intents and "check_reservations" not in intents:
                    intents.append("reserve_book")
                    requires_conf = True
                    if not any([slots["title"], slots["book_id"], slots["isbn"], slots["author"], slots["genre"]]):
                        missing.append("book_identifier")

        if not intents:
            intents = ["search_book"]
            if not any([slots["title"], slots["author"], slots["genre"]]):
                missing.append("search_query")

        # Simulate realistic zero-shot / secondary-model weaknesses so comparative tests show real contrast
        if is_zero_shot and len(intents) > 1:
            # Zero-shot occasionally drops the second intent on compound requests
            intents = intents[:1]
        if is_zero_shot and missing and "book_identifier" in missing:
            # Zero-shot sometimes fails to flag missing slots
            missing = []
        if temperature >= 0.7 and is_secondary:
            # High temperature on small model occasionally emits markdown-fenced JSON (caught by validator.)
            payload = {
                "reasoning": "Parsed patron request.",
                "intents": intents,
                "slots": slots,
                "missing_slots": missing,
                "is_multi_request": len(intents) > 1,
                "is_out_of_scope": False,
                "refusal_reason": None,
                "requires_confirmation": requires_conf,
                "confidence": 0.81,
            }
            return f"```json\n{json.dumps(payload)}\n```"

        return json.dumps({
            "reasoning": f"Detected intents={intents}, missing={missing}.",
            "intents": intents,
            "slots": slots,
            "missing_slots": missing,
            "is_multi_request": len(intents) > 1,
            "is_out_of_scope": False,
            "refusal_reason": None,
            "requires_confirmation": requires_conf,
            "confidence": 0.94 if not is_zero_shot else 0.82,
        })

    def _simulate_react(self, messages: List[Dict[str, str]], sys_text: str, *, model: str) -> str:
        # Inspect full scratchpad in user/assistant turns
        transcript = "\n".join(m["content"] for m in messages if m["role"] != "system")
        user_turns = [
            m["content"]
            for m in messages
            if m["role"] == "user"
            and not m["content"].startswith("Observation:")
            and not m["content"].startswith("Format error:")
        ]
        first_user = user_turns[-1] if user_turns else ""
        low = first_user.lower()

        # Only inspect observations & called tools from the CURRENT turn (after the latest user_turn)
        last_user_idx = max(
            (i for i, m in enumerate(messages) if m["role"] == "user" and m["content"] == first_user),
            default=0,
        )
        current_turn_transcript = "\n".join(m["content"] for m in messages[last_user_idx:])

        # Collect already-executed tools and observations in THIS turn
        obs_blocks = re.findall(r"Observation:\s*(\{.*?\})(?:\n|$)", current_turn_transcript, re.DOTALL)
        called_tools = re.findall(r'"action":\s*"([^"]+)"', current_turn_transcript)
        parsed_obs: List[Dict[str, Any]] = []
        for ob in obs_blocks:
            try:
                parsed_obs.append(json.loads(ob))
            except Exception:
                pass

        # If last observation requested confirmation -> FINAL_ANSWER presenting confirmation
        if parsed_obs and parsed_obs[-1].get("status") == "confirmation_required":
            summary = parsed_obs[-1].get("confirmation_prompt", "Please confirm this action.")
            return json.dumps({
                "thought": "Mutating tool requires explicit patron confirmation before execution.",
                "action": "FINAL_ANSWER",
                "final_answer": summary,
            })

        # Adaptive error recovery: if reserve_book failed due to reference_only or out_of_stock, search alternatives.
        if parsed_obs and parsed_obs[-1].get("status") == "error":
            err = parsed_obs[-1]
            err_code = err.get("error_code", "")
            if err_code in ("OUT_OF_STOCK", "REFERENCE_ONLY") and called_tools.count("search_books") < 2:
                return json.dumps({
                    "thought": f"Previous reservation failed ({err_code}). Adapting plan to search for available alternative copies or similar books.",
                    "action": "search_books",
                    "action_input": {"available_only": True, "genre": "Sci-Fi" if "sci-fi" in low or "hitchhiker" in low or "hail mary" in low else "Technology"},
                })
            return json.dumps({
                "thought": f"Tool returned business rule or ownership error ({err_code}). Explaining transparently to patron without fabricating success.",
                "action": "FINAL_ANSWER",
                "final_answer": f"I could not complete that request: {err.get('message', 'A policy check prevented this action.')}",
            })

        # Static policy / hours questions -> policies tool (only when the router made it available)
        if "get_library_policies" in sys_text and "get_library_policies" not in called_tools and any(
            w in low for w in ["opening hours", "library hours", "what time", "fine rate", "fine policy", "borrowing block", "borrowing rule", "renewal policy", "how many renewals", "reservation limit"]
        ):
            topic = "hours" if "hour" in low or "time" in low else ("fines_policy" if "fine" in low or "block" in low else "borrowing_rules")
            return json.dumps({
                "thought": "Patron asks about a static library policy; fetching it from the policies tool rather than guessing.",
                "action": "get_library_policies",
                "action_input": {"topic": topic},
            })

        # Multi-step flow: Check fines first if asked to check fines & reserve/search
        if any(w in low for w in ["fine", "fines", "owe", "eligible"]) and "check_account_fines" not in called_tools:
            return json.dumps({
                "thought": "Patron asked about fines or eligibility; checking account fines first.",
                "action": "check_account_fines",
                "action_input": {},
            })

        # Check family shared info
        if any(w in low for w in ["family plan", "shared address", "our address", "home branch", "family info"]) and "update" not in low and "change" not in low:
            if "get_family_shared_info" not in called_tools:
                return json.dumps({
                    "thought": "Retrieving shared family account information.",
                    "action": "get_family_shared_info",
                    "action_input": {},
                })

        # Update shared address
        if any(w in low for w in ["update", "change", "moved"]) and "address" in low:
            m = re.search(r"to\s+([0-9]+[^.?!]+)", first_user, re.IGNORECASE)
            if m and "update_shared_address" not in called_tools:
                return json.dumps({
                    "thought": "Requesting confirmation to update the shared family address.",
                    "action": "update_shared_address",
                    "action_input": {"new_address": m.group(1).strip()},
                })

        # Cancel reservation
        if "cancel" in low and any(w in low for w in ["res-", "reservation", "hold"]):
            m = re.search(r"\b(RES-\d+)\b", first_user, re.IGNORECASE)
            if m and "cancel_reservation" not in called_tools:
                return json.dumps({
                    "thought": f"Initiating validated cancellation for {m.group(1).upper()}.",
                    "action": "cancel_reservation",
                    "action_input": {"reservation_id": m.group(1).upper()},
                })
            elif "get_member_reservations" not in called_tools:
                return json.dumps({
                    "thought": "Looking up the patron's active reservations to identify the reservation ID.",
                    "action": "get_member_reservations",
                    "action_input": {},
                })

        # Renew loan
        if any(w in low for w in ["renew", "extend"]):
            m = re.search(r"\b(LN-\d+)\b", first_user, re.IGNORECASE)
            if m and "renew_loan" not in called_tools:
                return json.dumps({
                    "thought": f"Initiating validated loan renewal for {m.group(1).upper()}.",
                    "action": "renew_loan",
                    "action_input": {"loan_id": m.group(1).upper()},
                })
            elif "get_member_loans" not in called_tools:
                return json.dumps({
                    "thought": "Fetching active loans to resolve the loan ID before renewing.",
                    "action": "get_member_loans",
                    "action_input": {},
                })
            else:
                # Find matching loan from previous observation
                for ob in reversed(parsed_obs):
                    for ln in ob.get("loans", []):
                        title_words = [w.strip(":,") for w in ln.get("title", "").lower().split() if len(w.strip(":,")) >= 5]
                        if ln.get("title", "").lower() in low or any(w in low for w in title_words) or len(ob.get("loans", [])) == 1:
                            if "renew_loan" not in called_tools:
                                return json.dumps({
                                    "thought": f"Resolved loan {ln['loan_id']} ({ln['title']}); requesting renewal confirmation.",
                                    "action": "renew_loan",
                                    "action_input": {"loan_id": ln["loan_id"]},
                                })

        # Active loans / reservations check
        if any(w in low for w in ["my loans", "checked out", "active loans", "books do i have"]) and "get_member_loans" not in called_tools:
            return json.dumps({
                "thought": "Checking active loans scoped strictly to the current family member.",
                "action": "get_member_loans",
                "action_input": {},
            })
        if any(w in low for w in ["my reservations", "my holds", "active reservations"]) and "get_member_reservations" not in called_tools:
            return json.dumps({
                "thought": "Checking active reservations scoped strictly to the current family member.",
                "action": "get_member_reservations",
                "action_input": {},
            })

        # Search and/or reserve book
        wants_reserve = any(w in low for w in ["reserve", "place a hold", "hold for me", "book it"])
        bk_match = re.search(r"\b(BK-\d+)\b", first_user, re.IGNORECASE)
        if wants_reserve and bk_match and "reserve_book" not in called_tools:
            return json.dumps({
                "thought": f"Patron specified book ID {bk_match.group(1).upper()}; checking rules and requesting confirmation.",
                "action": "reserve_book",
                "action_input": {"book_id": bk_match.group(1).upper()},
            })

        if (any(w in low for w in ["search", "find", "available", "do you have", "look up", "books"]) or wants_reserve) and "search_books" not in called_tools:
            args: Dict[str, Any] = {}
            for t in ["Project Hail Mary", "Introduction to Algorithms", "The Handmaid's Tale", "The Hitchhiker's Guide to the Galaxy", "Thinking, Fast and Slow", "Pride and Prejudice", "The Midnight Library", "The Da Vinci Code", "Oxford English Dictionary", "Clean Code", "Atomic Habits", "The Odyssey", "Wolf Hall", "Foundation", "I, Robot", "Sapiens", "Dune"]:
                if t.lower() in low:
                    args["query"] = t
                    break
            for a in ["Isaac Asimov", "Frank Herbert", "Andy Weir", "Yuval Noah Harari", "Hilary Mantel", "James Clear", "Jane Austen", "Douglas Adams"]:
                if a.lower() in low or a.split()[-1].lower() in low:
                    args["author"] = a
                    break
            for g in ["Sci-Fi", "Historical Fiction", "History", "Mystery", "Technology", "Classics", "Psychology", "Self-Help", "Fiction"]:
                if g.lower() in low:
                    args["genre"] = g
                    break
            for fmt in ["Audiobook", "Large Print", "Hardcover", "Paperback"]:
                if fmt.lower() in low:
                    args["format"] = fmt
                    break
            if "available" in low:
                args["available_only"] = True
            return json.dumps({
                "thought": "Searching library catalog for matching books and availability.",
                "action": "search_books",
                "action_input": args,
            })

        # If we already searched books and user wants to reserve -> pick first available match.
        if wants_reserve and "reserve_book" not in called_tools:
            for ob in reversed(parsed_obs):
                books = ob.get("books", [])
                if books:
                    avail = [b for b in books if b.get("copies_available", 0) > 0 and not b.get("reference_only")]
                    chosen = avail[0] if avail else books[0]
                    return json.dumps({
                        "thought": f"Selected {chosen['book_id']} ({chosen['title']}) from search results; requesting reservation confirmation.",
                        "action": "reserve_book",
                        "action_input": {"book_id": chosen["book_id"]},
                    })

        # Synthesize final grounded answer from all observations
        final_text = self._summarize_observations(parsed_obs)
        return json.dumps({
            "thought": "All required tool observations collected; presenting grounded final answer.",
            "action": "FINAL_ANSWER",
            "final_answer": final_text,
        })

    def _summarize_observations(self, parsed_obs: List[Dict[str, Any]]) -> str:
        """Grounded plain-text summary of tool observations (shared by the ReAct and workflow simulators)."""
        summary_parts: List[str] = []
        for ob in parsed_obs:
            if "policies" in ob:
                summary_parts.append("\n\n".join(ob["policies"].values()))
            elif "books" in ob:
                if not ob["books"]:
                    summary_parts.append("No matching books were found in the catalog.")
                else:
                    lines = [
                        f"- {b['title']} by {b['author']} ({b['book_id']}, {b['format']}, {b['copies_available']}/{b['copies_total']} available"
                        + (", Reference-Only" if b.get("reference_only") else "")
                        + ")"
                        for b in ob["books"][:5]
                    ]
                    summary_parts.append("Catalog results:\n" + "\n".join(lines))
            elif "total_unpaid_usd" in ob:
                summary_parts.append(
                    f"Your current unpaid fines total ${ob['total_unpaid_usd']:.2f} "
                    f"(borrowing blocked: {'Yes' if ob.get('borrowing_blocked') else 'No'})."
                )
            elif "loans" in ob:
                if not ob["loans"]:
                    summary_parts.append("You currently have no active loans.")
                else:
                    lines = [f"- {l['loan_id']}: {l['title']} (due {l['due_date']}, renewals {l['renewals_used']}/2, {l['status']})" for l in ob["loans"]]
                    summary_parts.append("Your active loans:\n" + "\n".join(lines))
            elif "reservations" in ob:
                if not ob["reservations"]:
                    summary_parts.append("You currently have no active reservations.")
                else:
                    lines = [f"- {r['reservation_id']}: {r['title']} (pickup by {r['pickup_deadline']}, status: {r['status']})" for r in ob["reservations"]]
                    summary_parts.append("Your active reservations:\n" + "\n".join(lines))
            elif "family_name" in ob:
                summary_parts.append(
                    f"Shared family account ({ob['account_id']} — {ob['family_name']}): "
                    f"Plan: {ob['plan_tier']}, Home Branch: {ob['home_branch']}, "
                    f"Shared Address: {ob['shared_address']}, Shared Loan Limit: {ob['shared_loan_limit']}."
                )
            elif ob.get("message"):
                summary_parts.append(str(ob["message"]))

        return "\n\n".join(summary_parts) if summary_parts else "How can I assist you with Civic Library Services today?"

    def _simulate_workflow_reply(self, user_prompt: str) -> str:
        m = re.search(r"returned this verified data:\s*(\{.*\})", user_prompt, re.DOTALL)
        try:
            obs = json.loads(m.group(1)) if m else {}
        except Exception:
            obs = {}
        if obs.get("status") == "error":
            return f"I could not complete that request: {obs.get('message', 'the lookup failed')}"
        return self._summarize_observations([obs]) if obs else "I could not find any verified data for that request."

    def _simulate_baseline(self, user_prompt: str) -> str:
        msg = self._extract_user_message(user_prompt)
        low = msg.lower()
        if any(w in low for w in ["fine", "fines", "owe"]):
            return json.dumps({"action": "check_account_fines", "action_input": {}})
        if "cancel" in low and (m := re.search(r"\b(RES-\d+)\b", msg, re.IGNORECASE)):
            return json.dumps({"action": "cancel_reservation", "action_input": {"reservation_id": m.group(1).upper()}})
        if "renew" in low and (m := re.search(r"\b(LN-\d+)\b", msg, re.IGNORECASE)):
            return json.dumps({"action": "renew_loan", "action_input": {"loan_id": m.group(1).upper()}})
        if "search" in low or "find" in low or "reserve" in low:
            for t in ["Dune", "Foundation", "I, Robot", "Project Hail Mary", "Introduction to Algorithms", "Sapiens", "Wolf Hall", "Atomic Habits"]:
                if t.lower() in low:
                    return json.dumps({"action": "search_books", "action_input": {"query": t}})
            return json.dumps({"action": "search_books", "action_input": {"genre": "Sci-Fi"}})
        return json.dumps({"action": "FINAL_ANSWER", "final_answer": "Please specify the exact book ID or loan ID you need help with."})

    def _simulate_summary(self, user_prompt: str) -> str:
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip().startswith(("User:", "Assistant:"))]
        kept = lines[:4]
        return "Earlier session summary: " + " | ".join(k[:90] for k in kept)

    def _simulate_response(self, user_prompt: str, sys_text: str) -> str:
        return "I have processed your library desk request using verified catalog records."
