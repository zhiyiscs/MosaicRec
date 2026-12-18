"""A real LLM agent that solves MosaicRec tasks via multi-step tool calls.

Unlike the deterministic baselines, this agent sees ONLY the natural-language
query (never the hidden constraints). It runs an OpenAI-style tool-use loop over
the five :mod:`mosaicrec.tool_schemas` tools, then emits a final item set.

Compatible with any OpenAI-compatible endpoint (OpenAI, Infinigence, vLLM, ...),
since they share the chat-completions tool-calling protocol.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional

from .tool_schemas import (
    PARSER_TOOL_SCHEMAS,
    TOOL_NAMES,
    TOOL_SCHEMAS,
    TOOL_SCHEMAS_BY_TIER,
    dispatch,
    get_parser_tool_schemas,
    result_to_content,
)

SYSTEM_PROMPT_TEMPLATE = (
    "You are a controllable {entity} recommendation agent. The natural-language "
    "request has already been parsed into a fixed ConstraintSpec. Do not remove "
    "or weaken fields from that spec.\n\n"
    "You must:\n"
    "1. Use the tools to inspect the user's history, look up candidate "
    "metadata, search/filter the candidate pool, and self-check.\n"
    "2. Recommend EXACTLY the requested number of items, all drawn from the "
    "candidate pool, satisfying every constraint.\n\n"
    "Call check_constraints on your chosen set before finishing. When confident, "
    "stop calling tools and reply with ONLY a JSON object of the form "
    '{{"items": ["id1", "id2", ...]}} and nothing else.'
)

PARSER_SYSTEM_PROMPT = (
    "You are the constraint-understanding stage of a recommendation agent. "
    "Extract EVERY explicit clause from the request into one complete "
    "ConstraintSpec. The supported fields are exactly those in the "
    "submit_constraint_spec tool schema. Preserve numeric thresholds and "
    "operators. First make a checklist of every clause, then acquire evidence, "
    "then submit all fields together.\n\n"
    "FIELD ROUTING RULES (follow strictly):\n"
    "- include_genres: The query explicitly names a genre the items must belong "
    "to. Phrases like 'childrens reads', 'fantasy picks', 'mystery novels', "
    "'recommend books in [genre]' map here. Use the exact slug from metadata.\n"
    "- exclude_genres: 'Skip X titles entirely', 'Avoid anything in the X "
    "category', 'Steer clear of X' -> exclude_genres. Even if X looks like a "
    "shelf/tag slug, these ALWAYS go to exclude_genres, NEVER exclude_shelves.\n"
    "- include_shelves: ONLY explicit catalog-tag or shelf requirements "
    "patterns map here.\n"
    "- exclude_shelves: ONLY 'not tagged X' or 'not shelved as X' patterns.\n"
    "- keyword: an explicit literal title-or-tag substring requirement maps to "
    "keyword. Even if X looks like a shelf slug "
    "(e.g. 'children-s'), it goes to keyword, not include_shelves.\n\n"
    "MOST-READ GENRE RULE:\n"
    "- When the query says 'recommend in the reader's most-read genre' or "
    "'favorite genre', compute it from history and put it in include_genres.\n"
    "- BUT if the query ALSO explicitly names a genre (e.g. 'Put together "
    "childrens reads'), the explicit name IS the include_genres value. The "
    "most-read genre clause is already satisfied by the named genre.\n\n"
    "LONG-TAIL RULE:\n"
    "- 'at least N lesser-known books, titles with no more than T ratings' -> "
    "min_long_tail_items = N AND pop_threshold = T. Always copy the stated "
    "ratings number into pop_threshold; never leave it out.\n\n"
    "TEMPORAL RULE:\n"
    "- 'nothing older than N years as of 2025' means "
    "min_publication_year = 2025 - N, never max_publication_year.\n"
    "- 'published in or after YEAR' means min_publication_year = YEAR.\n\n"
    "HISTORY RULES:\n"
    "- Paginate through the ENTIRE history (all pages). If the request excludes "
    "already-read items, include every history item id in exclude_read_items.\n"
    "- If it excludes previously-read authors, join every history item to "
    "metadata and include every author id in exclude_read_authors.\n\n"
    "CROSS-SOURCE RULES (history x catalog joins):\n"
    "- 'no repeat authors' / 'exclude authors the reader has read' -> "
    "exclude_read_authors (collect ALL author ids from history items).\n"
    "- 'at least N from new/unread authors' -> min_new_authors = N AND "
    "read_author_ids = [all history author ids]. Do not populate "
    "exclude_read_authors unless the query separately bans every read author.\n"
    "- 'skip anything whose main genre is one of X, Y' / 'stay away from the "
    "well-trodden genres (X, Y)' -> exclude_history_genres = the listed "
    "genres.\n"
    "- 'main genre falls in the top N' / 'the N main genres this reader reads "
    "most' -> exclude_history_genres. Join every history item to its metadata, "
    "count history items by their primary_genre field, drop the genre in "
    "include_genres, and take the N most frequent. Return exactly N genres, "
    "not the reader's whole genre set.\n"
    "- 'items tagged X, Y' / 'tagged with at least one of: X, Y' -> "
    "require_history_shelves = the tags the query lists.\n"
    "- 'at least one of the top N' / 'the reader's N most-used subject tags' "
    "-> require_history_shelves. Count how many history items carry each entry "
    "of their 'genres' field (that field already excludes shelving-status tags "
    "like 'to-read'), drop the genre in include_genres, and take the N most "
    "frequent. Return exactly N tags.\n\n"
    "DO NOT:\n"
    "- Do NOT put 'Skip X titles' or 'Avoid the X category' into "
    "exclude_shelves. These ALWAYS go to exclude_genres.\n"
    "- Do NOT override an explicitly named genre with a computed most-read "
    "genre. If the query says 'childrens reads' and also says 'recommend in "
    "their most-read genre', include_genres = ['childrens'].\n"
    "- Do NOT put 'related to X' or 'theme X' values into include_shelves. "
    "These ALWAYS go to keyword.\n"
    "- Do NOT invent fields the query did not mention (e.g. do not add "
    "min_distinct_genres unless the query explicitly says 'cover N genres').\n\n"
    "You MUST finish by calling submit_constraint_spec exactly once, even if "
    "some evidence is unavailable."
)

# The routing rules quote the phrasings a request can actually use, so they have
# to be written in the domain's own vocabulary. An Amazon request never carries
# a release date, and a product's tag list is its category path with no
# shelving-status entries to discount, so those two rules differ in substance
# rather than in wording.
AMAZON_PARSER_SYSTEM_PROMPT = (
    "You are the constraint-understanding stage of a recommendation agent. "
    "Extract EVERY explicit clause from the request into one complete "
    "ConstraintSpec. The supported fields are exactly those in the "
    "submit_constraint_spec tool schema. Preserve numeric thresholds and "
    "operators. First make a checklist of every clause, then acquire evidence, "
    "then submit all fields together.\n\n"
    "FIELD ROUTING RULES (follow strictly):\n"
    "- include_genres: The query explicitly names a category the items must "
    "belong to. Phrases like 'video-games picks', 'recommend products tagged "
    "[category]', 'catalog category tag [category]' map here. Use the exact "
    "slug from metadata.\n"
    "- exclude_genres: 'Skip X items entirely', 'Avoid anything in the X "
    "category', 'No X products' -> exclude_genres. Even if X looks like a "
    "tag slug, these ALWAYS go to exclude_genres, NEVER exclude_shelves.\n"
    "- include_shelves: ONLY explicit catalog-tag requirements map here.\n"
    "- exclude_shelves: ONLY 'not tagged X' patterns.\n"
    "- keyword: an explicit literal title-or-tag substring requirement maps to "
    "keyword. Even if X looks like a category slug, it goes to keyword, not "
    "include_shelves.\n\n"
    "MOST-PURCHASED CATEGORY RULE:\n"
    "- When the query says 'the category this shopper buys from most often' or "
    "'favorite category', compute it from history and put it in "
    "include_genres.\n"
    "- BUT if the query ALSO explicitly names a category, the explicit name IS "
    "the include_genres value. The most-purchased clause is already satisfied "
    "by the named category.\n\n"
    "LONG-TAIL RULE:\n"
    "- 'at least N lesser-known products, items with no more than T ratings' -> "
    "min_long_tail_items = N AND pop_threshold = T. Always copy the stated "
    "ratings number into pop_threshold; never leave it out.\n\n"
    "CATALOG RULE:\n"
    "- Product records carry no release date. Never set min_publication_year "
    "or max_publication_year.\n\n"
    "HISTORY RULES:\n"
    "- Paginate through the ENTIRE history (all pages). If the request excludes "
    "already-bought items, include every history item id in "
    "exclude_read_items.\n"
    "- If it excludes brands bought before, join every history item to "
    "metadata and include every brand id in exclude_read_authors.\n\n"
    "CROSS-SOURCE RULES (history x catalog joins):\n"
    "- 'no repeat brands' / 'exclude brands the shopper has bought from' -> "
    "exclude_read_authors (collect ALL brand ids from history items; the "
    "'authors' metadata field holds the brand).\n"
    "- 'at least N from new brands' -> min_new_authors = N AND "
    "read_author_ids = [all history brand ids]. Do not populate "
    "exclude_read_authors unless the query separately bans every bought "
    "brand.\n"
    "- 'skip anything whose main category is one of X, Y' / 'stay away from the "
    "well-trodden categories (X, Y)' -> exclude_history_genres = the listed "
    "categories.\n"
    "- 'main category falls in the top N' / 'the N main categories this shopper "
    "buys from most' -> exclude_history_genres. Join every history item to its "
    "metadata, count history items by their primary_genre field, drop the "
    "category in include_genres, and take the N most frequent. Return exactly N "
    "categories, not the shopper's whole category set.\n"
    "- 'items tagged X, Y' / 'tagged with at least one of: X, Y' -> "
    "require_history_shelves = the tags the query lists.\n"
    "- 'at least one of the top N' / 'the shopper's N most-used catalog "
    "category tags' -> require_history_shelves. Count how many history items "
    "carry each entry of their 'genres' field, drop the category in "
    "include_genres, and take the N most frequent. Return exactly N tags.\n\n"
    "DO NOT:\n"
    "- Do NOT put 'Skip X items' or 'Avoid the X category' into "
    "exclude_shelves. These ALWAYS go to exclude_genres.\n"
    "- Do NOT override an explicitly named category with a computed "
    "most-purchased category.\n"
    "- Do NOT put 'related to X' or 'theme X' values into include_shelves. "
    "These ALWAYS go to keyword.\n"
    "- Do NOT invent fields the query did not mention (e.g. do not add "
    "min_distinct_genres unless the query explicitly says 'cover N "
    "categories').\n\n"
    "You MUST finish by calling submit_constraint_spec exactly once, even if "
    "some evidence is unavailable."
)

PARSER_SYSTEM_PROMPTS: Dict[str, str] = {
    "book": PARSER_SYSTEM_PROMPT,
    "product": AMAZON_PARSER_SYSTEM_PROMPT,
}


def _entity_name(task: Dict[str, Any]) -> str:
    category = str(task.get("candidate_category") or "item").lower()
    return {
        "book": "book",
        "product": "product",
        "business": "business",
        "restaurant": "business",
    }.get(category, "item")


def _parser_prompt(task: Dict[str, Any]) -> str:
    category = str(task.get("candidate_category") or "book").lower()
    return PARSER_SYSTEM_PROMPTS.get(category, PARSER_SYSTEM_PROMPT)


def prompt_fingerprint(tier: str = "basic", candidate_category: str = "book") -> str:
    """Stable hash recorded with runs to prove prompt/tool-schema freezing."""
    tier_schemas = TOOL_SCHEMAS_BY_TIER.get(tier, TOOL_SCHEMAS)
    payload = {
        "parser_prompt": PARSER_SYSTEM_PROMPTS.get(
            candidate_category, PARSER_SYSTEM_PROMPT
        ),
        "execution_prompt": SYSTEM_PROMPT_TEMPLATE,
        "parser_tools": get_parser_tool_schemas(tier),
        "execution_tools": tier_schemas,
        "tier": tier,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LLMToolAgent:
    name = "llm"

    def __init__(
        self,
        client: Any,
        model: str,
        max_steps: int = 10,
        temperature: float = 0.0,
        max_tokens: int = 800,
        verbose: bool = False,
        allowed_tools: Optional[List[str]] = None,
        completion_token_param: str = "max_tokens",
        send_temperature: bool = True,
        parser_max_steps: int = 16,
        tool_tier: str = "basic",
    ):
        """``client`` is an OpenAI-compatible client exposing
        ``client.chat.completions.create(...)`` with tool-calling support.

        ``allowed_tools`` restricts the exposed tool set for ablations:

        - ``None``      : expose all tools (full agent).
        - ``[]``        : expose no tools (the model must answer from the query
          and candidate pool alone).
        - a name list   : expose only those tools (e.g. drop ``check_constraints``
          for a "no self-check" ablation).

        ``tool_tier`` selects the tool configuration:

        - ``"basic"``    : original 10-item pages, IDs-only search
        - ``"standard"`` : pool summary, rich search, repair hints, 10-item pages
        - ``"oracle"``   : full candidate metadata in one call
        """
        self.client = client
        self.model = model
        self.max_steps = max_steps
        self.parser_max_steps = max(1, int(parser_max_steps))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.verbose = verbose
        self.tool_tier = tool_tier if tool_tier in TOOL_SCHEMAS_BY_TIER else "basic"
        if completion_token_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError(
                "completion_token_param must be max_tokens or max_completion_tokens"
            )
        self.completion_token_param = completion_token_param
        self.send_temperature = send_temperature
        tier_schemas = TOOL_SCHEMAS_BY_TIER.get(self.tool_tier, TOOL_SCHEMAS)
        if allowed_tools is None:
            self.tool_schemas = list(tier_schemas)
        else:
            allow = set(allowed_tools)
            self.tool_schemas = [t for t in tier_schemas if t["function"]["name"] in allow]
        self.last_predicted_spec: Dict[str, Any] = {}
        self.last_self_checks: List[Dict[str, Any]] = []
        self.last_best_items: List[str] = []
        # Track B sets this to the gold spec so construction can be measured with
        # grounding removed. See :meth:`recommend`.
        self.forced_spec: Optional[Dict[str, Any]] = None
        # Spec-only execution: withhold the raw request so the agent cannot
        # compensate for the spec by re-reading it.
        self.hide_query: bool = False
        self.reset_run_state()

    def reset_run_state(self) -> None:
        self.last_predicted_spec = {}
        self.last_self_checks = []
        self.last_best_items = []
        self.usage: Dict[str, Any] = {
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_sec": 0.0,
            "errors": 0,
            # A step whose output hit the token cap is unusable: the model
            # cannot emit a tool call or a final answer, so the step budget is
            # spent without progress. Counting these separates a model that
            # cannot solve the task from one that was never allowed to finish
            # a turn.
            "truncated_steps": 0,
            # Set when the loop ends without any model-produced set and the
            # candidate-pool prefix is returned instead. Such a task measures
            # the fallback, not the agent.
            "budget_exhausted": 0,
            # Steps whose completion budget had to be cut to fit the context
            # window. These still run, but with less room to answer.
            "context_shrunk_steps": 0,
        }

    def usage_snapshot(self) -> Dict[str, Any]:
        out = dict(self.usage)
        out["latency_sec"] = round(float(out["latency_sec"]), 4)
        return out

    def _create_completion(self, create_kwargs: Dict[str, Any]) -> Any:
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            # A context-overflow 400 is deterministic: the same request will
            # fail again, so the task-level retry cannot recover it. Shrink the
            # completion budget until the request fits. The server reports the
            # prompt size as a lower bound, so the budget it implies can still
            # overflow; halving guarantees the retries terminate.
            response = self._retry_within_context(create_kwargs, exc, started)
            if response is None:
                self.usage["errors"] += 1
                self.usage["latency_sec"] += time.perf_counter() - started
                if _context_overflow_budget(exc) is not None:
                    raise ContextWindowExhausted(str(exc)) from exc
                raise
        self.usage["api_calls"] += 1
        self.usage["latency_sec"] += time.perf_counter() - started
        usage = getattr(response, "usage", None)
        if usage is None:
            raw = getattr(response, "raw", None) or {}
            usage = raw.get("usage") if isinstance(raw, dict) else None
        if usage:
            def _get(*names: str) -> int:
                for name in names:
                    value = (
                        usage.get(name)
                        if isinstance(usage, dict)
                        else getattr(usage, name, None)
                    )
                    if value is not None:
                        return int(value)
                return 0

            prompt = _get("prompt_tokens", "input_tokens")
            completion = _get("completion_tokens", "output_tokens")
            total = _get("total_tokens") or prompt + completion
            self.usage["prompt_tokens"] += prompt
            self.usage["completion_tokens"] += completion
            self.usage["total_tokens"] += total
        choices = getattr(response, "choices", None) or []
        if choices and getattr(choices[0], "finish_reason", None) == "length":
            self.usage["truncated_steps"] += 1
        return response

    def _retry_within_context(
        self,
        create_kwargs: Dict[str, Any],
        exc: Exception,
        started: float,
    ) -> Optional[Any]:
        """Reissue a context-overflowing request with a smaller answer budget.

        Returns ``None`` when the failure is not a context overflow or no
        budget large enough to be useful still fits.
        """
        requested = int(create_kwargs.get(self.completion_token_param) or 0)
        for _ in range(_CONTEXT_SHRINK_ATTEMPTS):
            budget = _context_overflow_budget(exc)
            if budget is None:
                return None
            budget = min(budget, requested // 2)
            if budget < _MIN_COMPLETION_BUDGET:
                return None
            retry_kwargs = dict(create_kwargs)
            retry_kwargs[self.completion_token_param] = budget
            requested = budget
            self.usage["context_shrunk_steps"] += 1
            try:
                return self.client.chat.completions.create(**retry_kwargs)
            except Exception as retry_exc:  # noqa: BLE001 - shrink again
                exc = retry_exc
                self.usage["latency_sec"] += time.perf_counter() - started
        return None

    # -- construction helpers ------------------------------------------
    @classmethod
    def from_openai_compatible(
        cls, api_key: str, base_url: Optional[str], model: str, **kwargs: Any
    ) -> "LLMToolAgent":
        from openai import OpenAI

        if model.startswith("gpt-5"):
            # Reasoning models reject temperature=0 and count completion tokens
            # under a different parameter name.
            kwargs.setdefault("completion_token_param", "max_completion_tokens")
            kwargs.setdefault("send_temperature", False)
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        return cls(client=client, model=model, **kwargs)

    @classmethod
    def from_azure_openai(
        cls,
        api_key: str,
        azure_endpoint: str,
        api_version: str,
        model: str,
        **kwargs: Any,
    ) -> "LLMToolAgent":
        """Create an agent for an AzureOpenAI-shaped endpoint.

        Uses ``AzureOpenAI(azure_endpoint=..., api_key=..., api_version=...)``.
        The configured ``model`` is passed to ``chat.completions.create`` as
        the deployment/model name.
        """
        from openai import AzureOpenAI

        if model.startswith("gpt-5"):
            kwargs.setdefault("completion_token_param", "max_completion_tokens")
            kwargs.setdefault("send_temperature", False)
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            api_version=api_version,
        )
        return cls(client=client, model=model, **kwargs)

    # -- main entrypoint (matches the baseline agent interface) --------
    def recommend(self, task: Dict[str, Any], tools: Any, constraints: Dict[str, Any]) -> List[str]:
        """Return the recommended item ids. ``constraints`` (hidden label) is
        intentionally ignored: the agent only consumes the NL query."""
        candidate_list = list(task["candidate_list"])
        target_size = int(task["target_size"])
        tools.bind_candidate_pool(candidate_list)
        self.reset_run_state()

        if self.forced_spec is not None:
            # Track B: skip induction entirely. Appending the gold spec to the
            # query is not equivalent -- the parser still re-derives the spec and
            # its copy, not the gold one, is what reaches the constructor, so any
            # parser slip silently contaminates the construction measurement.
            parsed_constraints = dict(self.forced_spec)
        else:
            parsed_constraints = self.parse_spec(task, tools)
        if not isinstance(parsed_constraints, dict):
            parsed_constraints = {}
        parsed_constraints = dict(parsed_constraints)
        parsed_constraints.setdefault("target_size", target_size)
        self.last_predicted_spec = parsed_constraints

        # With the query present, an agent handed a flawed spec can silently
        # recover by re-deriving intent from the raw text, which makes the
        # constructor's contribution unattributable.
        request_line = (
            "Request: (withheld) the ConstraintSpec below is the complete and "
            "authoritative statement of the request.\n\n"
            if self.hide_query
            else f"Request: {task['query']}\n\n"
        )
        user_prompt = (
            f"User id: {task['user_id']}\n"
            + request_line
            + "Fixed parsed ConstraintSpec (use this exact object in filter/check "
            f"tools): {json.dumps(parsed_constraints, ensure_ascii=False)}\n\n"
            f"Candidate pool item ids ({len(candidate_list)}): "
            f"{json.dumps(candidate_list)}\n"
            f"You must return exactly {target_size} ids, all from this pool."
        )
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT_TEMPLATE.format(entity=_entity_name(task)),
            },
            {"role": "user", "content": user_prompt},
        ]

        for _ in range(self.max_steps):
            create_kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                self.completion_token_param: self.max_tokens,
            }
            if self.send_temperature:
                create_kwargs["temperature"] = self.temperature
            if self.tool_schemas:
                create_kwargs["tools"] = self.tool_schemas
                create_kwargs["tool_choice"] = "auto"
            try:
                response = self._create_completion(create_kwargs)
            except ContextWindowExhausted:
                break
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                final = self._parse_final(msg.content or "", candidate_list, target_size)
                if final is not None:
                    return final
                # Nudge once for a clean JSON answer, then continue the loop.
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Reply with ONLY a JSON object like "
                            '{"items": ["id1", ...]} containing exactly '
                            f"{target_size} ids from the candidate pool."
                        ),
                    }
                )
                continue

            # Echo the assistant tool-call turn, then answer each call.
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                content = self._run_tool(
                    tools,
                    tc.function.name,
                    tc.function.arguments,
                    fixed_constraints=parsed_constraints,
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": content}
                )
                # If the agent's explicit checker says the proposed set passes,
                # accept that set immediately. Otherwise some models keep
                # re-checking until the step budget is exhausted, after which
                # the old implementation discarded the valid checked set and
                # returned the arbitrary candidate-pool prefix.
                if tc.function.name == "check_constraints":
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                        report = json.loads(content)
                    except json.JSONDecodeError:
                        continue
                    checked = args.get("item_ids") or []
                    self.last_self_checks.append(
                        {
                            "item_ids": list(checked),
                            "report": report,
                        }
                    )
                    if len(checked) == target_size:
                        self.last_best_items = list(checked)
                    if (
                        report.get("overall_pass") is True
                        and len(checked) == target_size
                    ):
                        final = self._parse_final(
                            json.dumps({"items": checked}),
                            candidate_list,
                            target_size,
                        )
                        if final is not None and len(final) == target_size:
                            return final

        # Step budget exhausted: preserve the latest checked complete set
        # instead of discarding work and returning an arbitrary pool prefix.
        if len(self.last_best_items) == target_size:
            return self.last_best_items
        self.usage["budget_exhausted"] = 1
        return candidate_list[:target_size]

    # -- hybrid parsing entrypoint -------------------------------------
    def parse_spec(self, task: Dict[str, Any], tools: Any) -> Dict[str, Any]:
        """Run the tool loop to translate the query into a constraints dict.

        Used by :class:`HybridSolverAgent`; returns ``{}`` on parse failure.
        """
        allowed_names = {t["function"]["name"] for t in self.tool_schemas}
        tier_parser_schemas = get_parser_tool_schemas(self.tool_tier)
        parser_tools = [
            t
            for t in tier_parser_schemas
            if t["function"]["name"] == "submit_constraint_spec"
            or t["function"]["name"] in allowed_names
        ]
        user_prompt = (
            f"User id: {task['user_id']}\n"
            f"Entity type: {_entity_name(task)}\n"
            f"Request: {task['query']}\n\n"
            f"The final set size is {task['target_size']}. Translate ALL request "
            "clauses into one complete ConstraintSpec, resolving history-dependent "
            "values with tools when needed."
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": _parser_prompt(task)},
            {"role": "user", "content": user_prompt},
        ]
        last_constraints: Dict[str, Any] = {}
        submit_tool_available = any(
            t["function"]["name"] == "submit_constraint_spec"
            for t in parser_tools
        )
        # Reserve one extra forced-submit retry. Some gateways/models
        # occasionally emit a submit tool call without its required
        # ``constraints`` object; the first forced call receives a tool error
        # and the second can repair it without degrading to an empty spec.
        for step in range(self.parser_max_steps + 1):
            create_kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                self.completion_token_param: self.max_tokens,
            }
            if self.send_temperature:
                create_kwargs["temperature"] = self.temperature
            if parser_tools:
                create_kwargs["tools"] = parser_tools
                if (
                    submit_tool_available
                    and step >= self.parser_max_steps - 1
                ):
                    create_kwargs["tool_choice"] = {
                        "type": "function",
                        "function": {"name": "submit_constraint_spec"},
                    }
                else:
                    create_kwargs["tool_choice"] = "auto"
            try:
                response = self._create_completion(create_kwargs)
            except ContextWindowExhausted:
                break
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                blob = _first_json_blob(msg.content or "")
                if blob:
                    try:
                        obj = json.loads(blob)
                        if isinstance(obj, dict) and "constraints" in obj:
                            parsed = dict(obj["constraints"] or {})
                            parsed.setdefault("target_size", int(task["target_size"]))
                            self.last_predicted_spec = parsed
                            return parsed
                        if isinstance(obj, dict):
                            parsed = dict(obj)
                            parsed.setdefault("target_size", int(task["target_size"]))
                            self.last_predicted_spec = parsed
                            return parsed
                    except json.JSONDecodeError:
                        pass
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append(
                    {"role": "user", "content": 'Reply with ONLY {"constraints": {...}}.'}
                )
                continue
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                try:
                    tool_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    tool_args = {}
                if tc.function.name == "submit_constraint_spec":
                    submitted = tool_args.get("constraints")
                    if isinstance(submitted, dict):
                        submitted = dict(submitted)
                        submitted.setdefault("target_size", int(task["target_size"]))
                        self.last_predicted_spec = submitted
                        return submitted
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.function.name,
                            "content": result_to_content(
                                {
                                    "error": (
                                        "submit_constraint_spec requires a "
                                        "constraints object"
                                    )
                                }
                            ),
                        }
                    )
                    continue
                parsed_constraints = tool_args.get("constraints")
                if isinstance(parsed_constraints, dict) and parsed_constraints:
                    last_constraints = parsed_constraints
                content = self._run_tool(tools, tc.function.name, tc.function.arguments)
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": content}
                )
        # Preserve the latest structured parse emitted inside tool arguments
        # instead of silently degrading to an empty spec on step exhaustion.
        if last_constraints:
            last_constraints = dict(last_constraints)
            last_constraints.setdefault("target_size", int(task["target_size"]))
        else:
            self.usage["budget_exhausted"] = 1
        self.last_predicted_spec = last_constraints
        return last_constraints

    # -- internals ------------------------------------------------------
    def _run_tool(
        self,
        tools: Any,
        name: str,
        raw_arguments: str,
        fixed_constraints: Optional[Dict[str, Any]] = None,
    ) -> str:
        if name not in TOOL_NAMES:
            return result_to_content({"error": f"unknown tool: {name}"})
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return result_to_content({"error": "arguments were not valid JSON"})
        if (
            fixed_constraints is not None
            and name in {"filter_by_constraints", "check_constraints"}
        ):
            arguments["constraints"] = fixed_constraints
        try:
            result = dispatch(tools, name, arguments, tier=self.tool_tier)
        except Exception as exc:  # surface tool errors back to the model
            return result_to_content({"error": str(exc)})
        if self.verbose:
            print(f"  [tool] {name}({arguments}) -> {result_to_content(result, 200)}")
        return result_to_content(result)

    def _parse_final(
        self, content: str, candidate_list: List[str], target_size: int
    ) -> Optional[List[str]]:
        ids = self._extract_ids(content)
        if ids is None:
            return None
        pool = set(candidate_list)
        cleaned = [str(i) for i in ids if str(i) in pool]
        # de-duplicate while preserving order
        seen: set = set()
        unique = [i for i in cleaned if not (i in seen or seen.add(i))]
        if not unique:
            return None
        return unique[:target_size]

    @staticmethod
    def _extract_ids(content: str) -> Optional[List[Any]]:
        content = content.strip()
        # Try a strict JSON object/array first.
        for candidate in (content, _first_json_blob(content)):
            if not candidate:
                continue
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                return obj["items"]
            if isinstance(obj, list):
                return obj
        return None


# Below this, a step has too little room to emit a tool call or a final set,
# so shrinking further is not worth another request.
_MIN_COMPLETION_BUDGET = 256
# Leave headroom for tokens the server counts but the message does not report.
_CONTEXT_SAFETY_MARGIN = 64
# Halvings allowed before giving up on fitting a step into the window.
_CONTEXT_SHRINK_ATTEMPTS = 4


class ContextWindowExhausted(RuntimeError):
    """The conversation no longer leaves room for a usable answer.

    Distinct from a transient provider fault: retrying the task cannot help,
    so the agent stops and reports what it has instead of failing the run.
    """

# Server builds word the same overflow differently, so both forms are matched.
_CONTEXT_LIMIT_RES = (
    re.compile(
        r"maximum context length is (\d+) tokens.*?"
        r"prompt contains at least (\d+) input tokens",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"maximum context length is (\d+) tokens.*?"
        r"you requested \d+ tokens \((\d+) in the message",
        re.IGNORECASE | re.DOTALL,
    ),
)


def _context_overflow_budget(exc: Exception) -> Optional[int]:
    """Completion budget that still fits, or ``None`` if not an overflow error.

    Providers report the window and the prompt size in the 400 body; the
    difference is what remains for the completion.
    """
    for pattern in _CONTEXT_LIMIT_RES:
        match = pattern.search(str(exc))
        if match:
            context_len, prompt_tokens = (int(g) for g in match.groups())
            return context_len - prompt_tokens - _CONTEXT_SAFETY_MARGIN
    return None


def _first_json_blob(text: str) -> Optional[str]:
    """Return the first {...} or [...] substring, for lenient final parsing."""
    match = re.search(r"\{.*\}", text, re.DOTALL) or re.search(r"\[.*\]", text, re.DOTALL)
    return match.group(0) if match else None


HYBRID_SYSTEM_PROMPT = (
    "You are the parsing front-end of a hybrid recommendation system. You "
    "receive a single natural-language request. Use the tools to inspect the "
    "reader's history and candidate metadata as needed (e.g. to resolve "
    "'authors I've read', 'my most-read genre', or 'genres new to me'). Your job "
    "is NOT to pick the final items -- a deterministic solver does that. Instead, "
    "translate the request into the machine-checkable constraints object. When "
    "done, reply with ONLY a JSON object of the form "
    '{"constraints": { ... }} using the constraint fields, and nothing else.'
)


class HybridSolverAgent:
    """LLM parses the query into a spec; a deterministic solver constructs the set.

    This is the paper's flagship system: the LLM handles heterogeneous evidence
    acquisition and language understanding, while the solver guarantees set-level
    legality. It uses the same OpenAI-compatible tool loop as :class:`LLMToolAgent`
    but emits a constraints object, which the solver then satisfies.
    """

    name = "hybrid"

    def __init__(self, llm: "LLMToolAgent", node_budget: int = 60000):
        from .solver import ConstrainedSetSolver

        self.llm = llm
        self.solver = ConstrainedSetSolver(node_budget=node_budget)

    def recommend(self, task: Dict[str, Any], tools: Any, constraints: Dict[str, Any]) -> List[str]:
        from .schema import ConstraintSpec

        candidate_list = list(task["candidate_list"])
        target_size = int(task["target_size"])
        tools.bind_candidate_pool(candidate_list)
        self.llm.reset_run_state()
        parsed = self.llm.parse_spec(task, tools)
        spec = ConstraintSpec.from_dict(parsed)
        if spec.target_size is None:
            spec.target_size = target_size
        return self.solver.solve(candidate_list, spec, tools._meta, spec.target_size)

    @property
    def last_predicted_spec(self) -> Dict[str, Any]:
        return self.llm.last_predicted_spec

    @property
    def last_self_checks(self) -> List[Dict[str, Any]]:
        return self.llm.last_self_checks

    def usage_snapshot(self) -> Dict[str, Any]:
        return self.llm.usage_snapshot()
