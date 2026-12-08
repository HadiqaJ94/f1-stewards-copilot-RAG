"""Agent tools (stage 1): the functions the agent is allowed to call.

This module is the agent's "hands". Each tool takes simple arguments, calls the
library code that already exists (retrieval, the two F1 APIs, the penalty tally),
and returns plain data (lists / dicts / numbers) or a short error string.

Tools never crash on bad input or a failing API: they return an observation the
agent can read and react to -- the same "error-as-observation" style the existing
get_results and penalty_tally tools already use (e.g. "NOT_FOUND: ...").

Stage 1 adds the two new search tools and the calculator. The tool *schemas* (the
menu the model reads) and the dispatch/registry layer come in stage 2.
"""

from __future__ import annotations

import ast
import operator
from typing import Any, Dict, List, Optional

from f1copilot import retrieve
# Already-built tools, re-exported here so the agent finds all its tools in one place:
from f1copilot.f1data import get_results, get_race_control
from f1copilot.tally import penalty_tally
from f1copilot.analysis import analyse_incident

__all__ = [
    "search_regulations", "search_decisions", "calculator",
    "get_results", "get_race_control", "penalty_tally", "analyse_incident",
]


# --------------------------------------------------------------------------- #
# Retrieval tools                                                             #
# --------------------------------------------------------------------------- #

def _regulation_hit(hit: retrieve.Hit) -> Dict[str, Any]:
    """Keep only the regulation fields the agent needs to cite a rule."""
    c = hit.chunk
    return {
        "chunk_id": c.chunk_id,
        "article_ids": c.article_ids,   # canonical IDs, e.g. ["APL-IV-2d"]
        "rulebook": c.rulebook,         # "sporting" | "isc" | "appendix_l" | "appendix_b"
        "title": c.title,
        "text": c.text,
    }


def _decision_hit(hit: retrieve.Hit) -> Dict[str, Any]:
    """Keep only the fields the agent needs from a past stewards' decision."""
    c = hit.chunk
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,             # e.g. "2026-R21-doc045"
        "gp": c.gp,
        "round": c.round,
        "driver": c.driver,
        "penalty_type": c.penalty_type,
        "title": c.title,
        "text": c.text,
    }


def search_regulations(query: str, k: int = 5, rulebook: Optional[str] = None,
                       max_round: Optional[int] = None) -> List[Dict[str, Any]]:
    """Find the FIA rules that apply to an incident or question.

    Uses the retrieval setup that won on the dev set ("precedent_hybrid"): it ranks
    rules by the ones that similar past decisions cited, fused with a direct search of
    the rulebooks, so a rule no precedent cites can still surface. Returns up to k rule
    chunks, most relevant first.

    rulebook (optional) restricts results to one book:
    "sporting", "isc", "appendix_l" or "appendix_b".
    """
    # Over-fetch when filtering by rulebook so we still have k results after the filter.
    fetch = k if rulebook is None else max(4 * k, 20)
    hits = retrieve.search(query, source="regulations", k=fetch, mode="precedent_hybrid",
                           precedent_max_round=max_round)
    if rulebook is not None:
        hits = [h for h in hits if h.chunk.rulebook == rulebook]
    return [_regulation_hit(h) for h in hits[:k]]


def search_decisions(query: str, k: int = 5, driver: Optional[str] = None,
                     gp: Optional[str] = None, max_round: Optional[int] = None) -> List[Dict[str, Any]]:
    """Find past 2026 stewards' decisions -- for "what happened" questions and for precedents.

    Optional filters:
      driver     -- only decisions about this driver (name or surname)
      gp         -- only this Grand Prix (e.g. "Monaco")
      max_round  -- only decisions up to this round (keeps held-out incidents out of
                    the precedents the agent sees, so it never grades on the answer)
    """
    hits = retrieve.search(query, source="decisions", k=k, mode="hybrid",
                           driver=driver, gp=gp, max_round=max_round)
    return [_decision_hit(h) for h in hits]


# --------------------------------------------------------------------------- #
# Calculator  (safe arithmetic, nothing else can be evaluated)               #
# --------------------------------------------------------------------------- #

# The only operations the calculator allows. Anything outside this set is rejected.
_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    """Walk the parsed expression, allowing only numbers and the operators above."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):                      # a number literal
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numbers are allowed")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        if isinstance(node.op, ast.Pow) and abs(_eval_node(node.right)) > 100:
            raise ValueError("exponent too large")          # block things like 9 ** 9 ** 9
        return _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> Any:
    """Evaluate a plain arithmetic expression safely: + - * / // % ** and parentheses.

    No names, function calls or attributes are allowed, so there is nothing to exploit.
    Returns a number, or a string "INVALID_EXPRESSION: ..." the agent can read.
    """
    try:
        return _eval_node(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "INVALID_EXPRESSION: division by zero."
    except Exception as e:
        return f"INVALID_EXPRESSION: {e} (allowed: numbers and + - * / // % ** with parentheses)."


# =========================================================================== #
# Stage 2: tool schemas + dispatch (what lets the model actually call a tool) #
# =========================================================================== #

def _tool(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    """Build one OpenAI-style tool schema (the shape llm.chat(tools=...) expects)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


# The "menu" the model reads. One entry per tool it is allowed to call.
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    _tool(
        "search_regulations",
        "Find the FIA rules that apply to an incident or question. Returns rule chunks with their article IDs.",
        {
            "query": {"type": "string", "description": "The incident or question, in plain language."},
            "k": {"type": "integer", "description": "How many rules to return (default 5).", "minimum": 1, "maximum": 10},
            "rulebook": {"type": "string", "enum": ["sporting", "isc", "appendix_l", "appendix_b"],
                         "description": "Optional: restrict to one rulebook."},
        },
        ["query"],
    ),
    _tool(
        "search_decisions",
        "Find past 2026 stewards' decisions, for 'what happened' questions and for precedents. Supports driver/GP/round filters.",
        {
            "query": {"type": "string", "description": "What to look for, in plain language."},
            "k": {"type": "integer", "description": "How many decisions to return (default 5).", "minimum": 1, "maximum": 10},
            "driver": {"type": "string", "description": "Optional: only decisions about this driver (name or surname)."},
            "gp": {"type": "string", "description": "Optional: only this Grand Prix, e.g. 'Monaco'."},
            "max_round": {"type": "integer", "description": "Optional: only decisions up to this round (leakage guard)."},
        },
        ["query"],
    ),
    _tool(
        "get_results",
        "Official race classification (positions, drivers, teams, grid, status, points) for one Grand Prix.",
        {
            "season": {"type": "integer", "description": "Season year (default 2026)."},
            "round": {"type": "integer", "description": "Round number 1-23. Give this or gp_name."},
            "gp_name": {"type": "string", "description": "Grand Prix name, e.g. 'Las Vegas'. Give this or round."},
            "top": {"type": "integer", "description": "How many positions to return (default 20)."},
        },
        [],
    ),
    _tool(
        "get_race_control",
        "Race-control messages (flags, safety car, investigations, penalties) for one session.",
        {
            "gp_name": {"type": "string", "description": "Grand Prix name, e.g. 'Monaco'."},
            "session": {"type": "string",
                        "enum": ["race", "qualifying", "sprint", "sprint qualifying",
                                 "practice 1", "practice 2", "practice 3"],
                        "description": "Which session (default 'race')."},
            "season": {"type": "integer", "description": "Season year (default 2026)."},
            "category": {"type": "string", "enum": ["Flag", "SafetyCar", "Other", "SessionStatus"],
                         "description": "Optional: filter by message category."},
            "driver_number": {"type": "integer", "description": "Optional: only messages about this car number."},
            "limit": {"type": "integer", "description": "Max messages to return (default 30)."},
        },
        ["gp_name"],
    ),
    _tool(
        "calculator",
        "Evaluate a plain arithmetic expression (+ - * / // % ** and parentheses). Numbers only, nothing else.",
        {"expression": {"type": "string", "description": "e.g. '5 + 10' or '(62+45)/2'."}},
        ["expression"],
    ),
    _tool(
        "penalty_tally",
        "Count one driver's stewards' outcomes (penalties by type, seconds, grid places, fines) over a range of rounds.",
        {
            "driver": {"type": ["string", "integer"], "description": "Driver name/surname or car number."},
            "from_round": {"type": "integer", "description": "First round to count (default 1)."},
            "until_round": {"type": "integer", "description": "Last round to count (default: latest)."},
        },
        ["driver"],
    ),
    _tool(
        "analyse_incident",
        "Prepare an evidence-based analysis of an on-track incident for a human steward: rules that may "
        "apply, comparable past decisions with what the stewards decided, the range of outcomes, decisive "
        "factors and missing evidence. It never gives a verdict or a penalty: a human decides. Use this for "
        "any question about whether an incident breaks a rule or what should happen.",
        {
            "incident": {"type": "string", "description": "The incident, described in plain words."},
            "session": {"type": "string", "description": "Optional: the session, e.g. 'Race', 'Qualifying'."},
            "max_round": {"type": "integer", "description": "Optional: only use past decisions up to this round."},
        },
        ["incident"],
    ),
]

# name -> schema, and name -> function. Both built from the list above so they never drift apart.
SCHEMA_BY_NAME: Dict[str, Dict[str, Any]] = {s["function"]["name"]: s for s in TOOL_SCHEMAS}
REGISTRY = {name: globals()[name] for name in SCHEMA_BY_NAME}

# Tool results that are plain strings starting with one of these codes mean "the tool ran but
# could not answer" (an observation the agent reads), not a success.
ERROR_PREFIXES = (
    "NOT_FOUND", "API_UNAVAILABLE", "INVALID_ARGUMENT", "INVALID_EXPRESSION",
    "UNKNOWN_DRIVER", "AMBIGUOUS_DRIVER", "NO_RESULTS", "UNSUPPORTED",
)

_PYTYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
            "array": list, "object": dict}


def _type_ok(expected: Any, val: Any) -> bool:
    """Does val match the JSON-schema type (which may be a single type or a list of types)?"""
    types = expected if isinstance(expected, list) else [expected]
    for t in types:
        py = _PYTYPES.get(t)
        if py is None:
            return True
        if t in ("integer", "number") and isinstance(val, bool):
            continue                     # bool is a subclass of int; don't accept it as a number
        if isinstance(val, py):
            return True
    return False


def validate_args(name: str, args: Dict[str, Any]) -> Optional[str]:
    """Check a tool call against its schema. Returns None if valid, else an error string."""
    params = SCHEMA_BY_NAME[name]["function"]["parameters"]
    props, required = params["properties"], params.get("required", [])
    unknown = [k for k in args if k not in props]
    if unknown:
        return f"INVALID_ARGUMENT: unknown argument(s) {unknown} for {name}. Allowed: {list(props)}."
    missing = [r for r in required if args.get(r) is None]
    if missing:
        return f"INVALID_ARGUMENT: missing required argument(s) {missing} for {name}."
    for key, val in args.items():
        if val is None:
            continue
        spec = props[key]
        if not _type_ok(spec.get("type"), val):
            return f"INVALID_ARGUMENT: {key} should be {spec.get('type')}, got {type(val).__name__}."
        if "enum" in spec and val not in spec["enum"]:
            return f"INVALID_ARGUMENT: {key} must be one of {spec['enum']}."
    return None


def classify_call(result: Any) -> str:
    """Label a finished tool run: 'ok' (usable result) or 'tool_error' (an error observation)."""
    if isinstance(result, str) and result.split(":", 1)[0] in ERROR_PREFIXES:
        return "tool_error"
    return "ok"


# Evidence cutoff for evaluation runs (set by agent.run(max_round=...), never by the model):
# decisions after this round are invisible to every tool that reads past decisions, so the
# agent cannot see a held-out incident's own outcome. None = the whole season (normal use).
EVIDENCE_MAX_ROUND: Optional[int] = None
_ROUND_LIMITED = {"search_decisions", "search_regulations", "analyse_incident"}


def _apply_cutoff(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if EVIDENCE_MAX_ROUND is None or name not in _ROUND_LIMITED:
        return args
    asked = args.get("max_round")
    cap = EVIDENCE_MAX_ROUND if asked is None else min(int(asked), EVIDENCE_MAX_ROUND)
    return {**args, "max_round": cap}


def dispatch(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Run one tool call safely. Never raises.

    Returns {"ok": bool, "kind": str, "observation": <result or error string>} where kind is:
      "dispatch_reject" - unknown tool or invalid arguments (a hallucinated call)
      "tool_error"      - the tool ran but returned an error observation (API down, not found, ...)
      "ok"              - a usable result
    """
    if name not in REGISTRY:
        return {"ok": False, "kind": "dispatch_reject",
                "observation": f"UNKNOWN_TOOL: {name}. Available tools: {list(REGISTRY)}."}
    error = validate_args(name, args)
    if error:
        return {"ok": False, "kind": "dispatch_reject", "observation": error}
    try:
        result = REGISTRY[name](**_apply_cutoff(name, args))
    except Exception as e:                # a tool should never crash the agent; report it instead
        return {"ok": False, "kind": "tool_error",
                "observation": f"TOOL_ERROR: {name} raised {type(e).__name__}: {e}"}
    kind = classify_call(result)
    return {"ok": kind == "ok", "kind": kind, "observation": result}


__all__ += ["TOOL_SCHEMAS", "SCHEMA_BY_NAME", "REGISTRY", "validate_args", "classify_call", "dispatch"]


# --------------------------------------------------------------------------- #
# final_answer: the explicit terminator (termination is itself a tool call) #
# --------------------------------------------------------------------------- #

def final_answer(answer: str, citations: Optional[List[str]] = None) -> Dict[str, Any]:
    """The model calls this to FINISH, instead of stopping on its own.

    "The model will stop by itself" is not a termination condition: "no tool call" is ambiguous
    and the cost of not stopping is unbounded. So the loop ends only when the model calls
    final_answer. In the graph, should_continue detects this call and ends; this function just
    echoes the answer back (so the plain hand-rolled loop works too).
    """
    return {"answer": answer, "citations": citations or []}


# final_answer is special (it ends the loop), so we attach it to the registry after the fact.
TOOL_SCHEMAS.append(_tool(
    "final_answer",
    "Finish the task and return your final answer to the steward. Call this once you have "
    "gathered enough evidence. Put your citations (the article IDs and document IDs you used) "
    "both in the answer text and in the citations list.",
    {
        "answer": {"type": "string",
                   "description": "The full evidence-based answer for the steward, citing rules and decisions."},
        "citations": {"type": "array", "items": {"type": "string"},
                      "description": "The IDs you relied on, e.g. ['APL-IV-2b', '2026-R15-doc066']."},
    },
    ["answer"],
))
SCHEMA_BY_NAME["final_answer"] = TOOL_SCHEMAS[-1]
REGISTRY["final_answer"] = final_answer
__all__ += ["final_answer"]
