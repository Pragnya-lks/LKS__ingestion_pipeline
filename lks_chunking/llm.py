"""Stage-2 reasoning LLM (GLM) client.

Per the spec (Section 7 design principle) LLM reasoning is the *second* pass:
it is only asked to classify blocks the deterministic state machine could not,
to assign roles the deterministic cues did not cover, and to help assemble the
final chunk JSON. Every reasoning answer is validated:

  * Section 7.2 "quote-a-token" rule -- the justification must quote a token
    that actually appears in the block (verified by string match) or the answer
    is rejected and the block becomes Z15.
  * Metadata answers are checked against invariant V9 grounding by the caller.

The client targets the OpenAI-compatible endpoint
``http://192.168.101.171:32530/v1``. If the endpoint is unreachable every
method degrades to ``None`` so the deterministic pipeline still emits output.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

import requests

from .config import SETTINGS
from .taxonomy import ROLES, ZONE_KEYS, taxonomy_table


class GlmClient:
    def __init__(self) -> None:
        self.base = SETTINGS.llm_base_url
        self.model = SETTINGS.llm_model
        self.key = SETTINGS.llm_api_key
        self.enabled = True
        self._resolved = False

    # -- infra ------------------------------------------------------------
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key and self.key != "EMPTY":
            h["Authorization"] = f"Bearer {self.key}"
        return h

    def _resolve_model(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        if self.model:
            return
        try:
            r = requests.get(self.base + "/models", headers=self._headers(), timeout=(SETTINGS.http_connect_timeout, 15))
            r.raise_for_status()
            data = r.json().get("data") or []
            if data:
                self.model = data[0]["id"]
        except Exception:  # noqa: BLE001
            self.enabled = False

    def _chat(self, system: str, user: str, max_tokens: int = 512,
              json_mode: bool = False) -> Optional[str]:
        if not self.enabled:
            return None
        self._resolve_model()
        if not self.model:
            self.enabled = False
            return None
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        # Ask the OpenAI-compatible server for guaranteed JSON when supported.
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = requests.post(self.base + "/chat/completions", json=payload,
                              headers=self._headers(), timeout=(SETTINGS.http_connect_timeout, SETTINGS.http_timeout))
            if json_mode and r.status_code == 400:
                # server rejected response_format -> retry without it (prompt still asks for JSON)
                payload.pop("response_format", None)
                r = requests.post(self.base + "/chat/completions", json=payload,
                                  headers=self._headers(), timeout=(SETTINGS.http_connect_timeout, SETTINGS.http_timeout))
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:  # noqa: BLE001
            self.enabled = False   # stop hammering a dead endpoint
            return None

    @staticmethod
    def _extract_json(text: str) -> Optional[dict]:
        if not text:
            return None
        s = text.strip()
        # strip ```json ... ``` fences the model may add
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s).strip()
        # fast path: the whole thing is JSON
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
        # fallback: first balanced {...} object
        start = s.find("{")
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except json.JSONDecodeError:
                        break
        return None

    # -- Section 7.2 constrained zone fallback ---------------------------
    def classify_zone(self, block_text: str, prev_text: str, next_text: str,
                      current_state: str) -> Optional[str]:
        """Return one zone label, validated by the quote-a-token rule."""
        sys = (
            "You are a segmentation classifier for Indian court judgments. "
            "Assign the CURRENT block to exactly one zone from the closed taxonomy. "
            "Reply with strict JSON: {\"zone\": \"Zn_NAME\", \"quote\": \"<verbatim "
            "token copied from the CURRENT block>\"}. The quote MUST be a substring "
            "of the current block."
        )
        user = (
            f"Taxonomy:\n{taxonomy_table()}\n\n"
            f"Current state: {current_state}\n"
            f"Previous block: {prev_text[:300]!r}\n"
            f"CURRENT block: {block_text[:600]!r}\n"
            f"Next block: {next_text[:300]!r}\n"
        )
        obj = self._extract_json(self._chat(sys, user) or "")
        if not obj:
            return None
        zone, quote = obj.get("zone"), obj.get("quote") or ""
        if zone in ZONE_KEYS and quote and quote in block_text:
            return zone
        return None  # rejected -> caller assigns Z15

    # -- Section 8.2 role tagging fallback -------------------------------
    def classify_role(self, unit_text: str, prev_role: Optional[str]) -> Optional[str]:
        sys = (
            "Assign a discourse role to this paragraph of an Indian judgment. "
            "Reply strict JSON {\"role\": \"<one of the closed set>\", "
            "\"quote\": \"<verbatim token from the paragraph>\"}."
        )
        user = (
            f"Closed role set: {', '.join(ROLES)}\n"
            f"Previous role: {prev_role}\n"
            f"Paragraph: {unit_text[:900]!r}\n"
        )
        obj = self._extract_json(self._chat(sys, user) or "")
        if not obj:
            return None
        role, quote = obj.get("role"), obj.get("quote") or ""
        if role in ROLES and quote and quote in unit_text:
            return role
        return None

    # -- optional metadata assist (validated for grounding by caller) -----
    def extract_metadata(self, front_text: str) -> Optional[dict]:
        sys = (
            "Extract judgment metadata as strict JSON. Only copy values VERBATIM "
            "from the text; use null if absent. Keys: appellant (list), respondent "
            "(list), other_parties (list), court (list), judge (list), author_judge "
            "(string|null), case_number (string|null), neutral_citation (string|null), "
            "journal_citation (string|null), order_date (string|null, ISO-8601 if "
            "derivable), catchwords (list), acts_referred (list), keywords (list), "
            "counsel (object with appellant/respondent/others lists)."
        )
        obj = self._extract_json(
            self._chat(sys, front_text[:6000], max_tokens=1200, json_mode=True) or "")
        return obj

    # -- full-document structured extraction (the exact judgment JSON) ----
    _JUDGMENT_SYSTEM = (
        "You are a senior Indian legal analyst extracting a Supreme Court / High "
        "Court judgment into a STRICT JSON object. Read the WHOLE document.\n\n"
        "Rules:\n"
        "1. Return ONLY a single JSON object, no prose, no markdown fences.\n"
        "2. FACTUAL fields (parties, court, judges, numbers, citations, dates, acts, "
        "counsel) must be copied VERBATIM from the text; use null / [] if truly absent. "
        "Do NOT invent.\n"
        "3. ANALYTICAL fields (issues, ratio_decidendi, held, key_clauses, head_note) "
        "must be grounded strictly in the judgment's own words — summarise faithfully, "
        "add nothing that is not supported by the text.\n"
        "4. order_date must be ISO-8601 (YYYY-MM-DD) if derivable, else null.\n\n"
        "JSON shape (use exactly these keys):\n"
        "{\n"
        '  "title": string|null,                       // "Appellant vs Respondent"\n'
        '  "appellant": [string], "respondent": [string], "other_parties": [string],\n'
        '  "court": [string], "judge": [string], "author_judge": string|null,\n'
        '  "case_number": string|null,\n'
        '  "neutral_citation": string|null, "journal_citation": string|null,\n'
        '  "order_date": string|null,\n'
        '  "catchwords": [string], "acts_referred": [string], "keywords": [string],\n'
        '  "citations": [{"citation": string, "cited_case": string|null, "treatment": string|null}],\n'
        '  "counsel": {"appellant": [string], "respondent": [string], "others": [string]},\n'
        '  "head_note": string|null,\n'
        '  "issues": [string],                         // questions of law framed\n'
        '  "ratio_decidendi": [string],                // the binding legal principle(s)\n'
        '  "held": string|null,                        // the holding / what was decided\n'
        '  "key_clauses": [string],                    // pivotal sentences / operative directions\n'
        '  "result": string|null                       // e.g. Allowed / Dismissed / Partly Allowed\n'
        "}"
    )

    def extract_judgment(self, doc_text: str, max_chars: int = 60000,
                         max_tokens: int = 4096) -> Optional[dict]:
        """One call: full document text -> the complete structured judgment JSON."""
        obj = self._extract_json(
            self._chat(self._JUDGMENT_SYSTEM, doc_text[:max_chars],
                       max_tokens=max_tokens, json_mode=True) or "")
        return obj
