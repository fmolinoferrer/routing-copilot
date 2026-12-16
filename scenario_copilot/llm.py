"""The LangChain layer for the scenario copilot. Everything that calls a model is here.

Two calls, both structured output into `ScenarioDelta`:
  interpret()    - a new instruction -> what the user asked to change (unknowns left None)
  fill_answers() - the user's answer to our clarifying questions -> the same delta, gaps filled

The model is told NOT to guess. Deciding what is still ambiguous, and asking about it,
is done by plain code in graph.py, so that behaviour is deterministic and testable.

Pick any LangChain model with ROUTING_COPILOT_MODEL ("provider:model"). Without that
provider's API key (or with ROUTING_COPILOT_OFFLINE=1) a keyword parser stands in.
"""

from __future__ import annotations

import json
import os
import re

from .data import ALL_CARRIERS
from .state import ScenarioDelta, WindowChange

MODEL = os.getenv("ROUTING_COPILOT_MODEL", "anthropic:claude-sonnet-5-5")

# Which env var holds the key for each LangChain provider. Add yours here if it's missing.
# Providers not listed (e.g. "ollama" running locally) are assumed to need no key.
PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "mistralai": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY",
    "bedrock_converse": "AWS_ACCESS_KEY_ID",
}


def offline() -> bool:
    """No usable model configured -> the deterministic keyword parser stands in."""
    if os.getenv("ROUTING_COPILOT_OFFLINE") == "1":
        return True
    key_var = PROVIDER_KEYS.get(MODEL.split(":", 1)[0])
    return bool(key_var) and not os.getenv(key_var)


def _structured():
    from langchain.chat_models import init_chat_model

    return init_chat_model(MODEL).with_structured_output(ScenarioDelta, method="json_schema")


SYSTEM = """You turn a transportation analyst's request into a ScenarioDelta: the CHANGES they want
to a load-optimization scenario. Settings that exist:
- pickup window: days early / days late a load may be picked up vs the requested date
- delivery window: days early / days late a load may be delivered vs the requested date
- intermodal (rail): on/off, and which intermodal rates may be used: contract, spot, or both
- max stops per truck (1-6)
- excluded carriers. Roster (exact names): {roster}

Rules:
- Only fill what the user actually said. If they say "shipment window" or just "window", target is null.
  If they don't say early or late, direction is null. If they allow intermodal without naming rates,
  intermodal_rates is null. Never guess; null fields are asked about separately.
- "expand / widen / add N days" -> action "expand". "make it / set to N days" -> action "set".
- Anything the settings can't express goes in out_of_scope, in the user's words.

Current settings: {settings}"""


def _system(settings: dict) -> str:
    return SYSTEM.format(settings=json.dumps(settings), roster=", ".join(ALL_CARRIERS))


def interpret(message: str, settings: dict, prior: dict | None = None) -> dict:
    """New instruction -> delta. `prior` is an earlier, unapproved delta to build on (revisions)."""
    if offline():
        delta = _keyword_parse(message).model_dump()
        return _merge(prior, delta) if prior else delta
    prompt = _system(settings)
    if prior:
        prompt += f"\n\nThe user is revising this pending change; return the full updated change:\n{json.dumps(prior)}"
    return _structured().invoke([("system", prompt), ("user", message)]).model_dump()


def fill_answers(delta: dict, questions: list[str], answer: str, settings: dict) -> dict:
    """User's reply to clarifying questions -> the same delta with those gaps filled."""
    if offline():
        return _keyword_fill(delta, answer)
    prompt = (_system(settings)
              + f"\n\nPending change (null = unknown):\n{json.dumps(delta)}"
              + "\n\nWe asked:\n- " + "\n- ".join(questions)
              + "\n\nReturn the full pending change with the user's answers filled in. "
                "Leave a field null if the answer doesn't settle it.")
    return _structured().invoke([("system", prompt), ("user", answer)]).model_dump()


# ------------------------------------------------------------------ offline stand-in

def _keyword_parse(text: str) -> ScenarioDelta:
    t = text.lower()
    d = ScenarioDelta()
    # carrier names first, then blank them out so 'J.B. Hunt Intermodal' doesn't read as 'allow intermodal'
    if m := re.search(r"\b(?:exclude|drop|remove|no more|stop using|don't use|do not use)\s+(?:carriers?\s+)?([\w&+.\- ]+?)(?:[,.;]|\band\b|$)", text, re.I):
        d.exclude_carriers = [_carrier_name(m.group(1).strip())]
        t = t.replace(m.group(1).lower(), " ")
    if m := re.search(r"\b(?:allow|re-?include|bring back|add back)\s+(?:carriers?\s+)?([\w&+.\- ]+?)\s+(?:back|again)\b", text, re.I):
        d.include_carriers = [_carrier_name(m.group(1).strip())]
        t = t.replace(m.group(1).lower(), " ")
    if re.search(r"window|\bearl(y|ier)\b|\blater?\b|flex|widen|expand|extend|loosen", t):
        days = re.search(r"(\d+)\s*(?:more\s*)?days?", t)
        d.window_changes.append(WindowChange(
            target=_target(t), direction=_direction(t),
            days=int(days.group(1)) if days else None,
            action="set" if re.search(r"\bset\b|make it|exactly", t) else "expand"))
    if re.search(r"\b(no|disable|turn off|without|remove)\b[^.]*\b(intermodal|rail|imdl)\b", t):
        d.intermodal = False
    elif re.search(r"intermodal|\brail\b|imdl", t):
        d.intermodal = True
        d.intermodal_rates = _rates(t)
    if m := re.search(r"(\d+)\s*stops?", t):
        d.max_stops = int(m.group(1))
    return d


def _carrier_name(raw: str) -> str:
    """Map 'jb hunt' / 'odfl'-ish input onto the roster when it's unambiguous; else keep raw."""
    key = re.sub(r"[^a-z]", "", raw.lower())
    hits = [c for c in ALL_CARRIERS if key and (key in re.sub(r"[^a-z]", "", c.lower())
                                                or re.sub(r"[^a-z]", "", c.lower()).startswith(key))]
    return hits[0] if len(hits) == 1 else raw


def _target(t):
    p, dl = bool(re.search(r"pick ?up", t)), "deliver" in t
    return "both" if (p and dl) or "both windows" in t else "pickup" if p else "delivery" if dl else None


def _direction(t):
    e, l = bool(re.search(r"\bearl(y|ier)\b", t)), bool(re.search(r"\blater?\b", t))
    return "both" if (e and l) or re.search(r"(both|either|each) (ways?|directions?)", t) else \
        "early" if e else "late" if l else None


def _rates(t):
    c, s = "contract" in t, "spot" in t
    if re.search(r"both rates|either rate|all rates", t):
        return "both"
    return "both" if c and s else "contract" if c else "spot" if s else None


def _keyword_fill(delta: dict, answer: str) -> dict:
    t = answer.lower()
    for w in delta["window_changes"]:
        w["target"] = w["target"] or _target(t)
        w["direction"] = w["direction"] or _direction(t)
        if w["days"] is None and (m := re.search(r"(\d+)", t)):
            w["days"] = int(m.group(1))
    if delta.get("intermodal") and not delta.get("intermodal_rates"):
        delta["intermodal_rates"] = _rates(t)
    named = [c for c in ALL_CARRIERS if c.lower() in t]
    for key in ("exclude_carriers", "include_carriers"):
        unknown = [c for c in delta.get(key, []) if c not in ALL_CARRIERS]
        if unknown and named:
            delta[key] = [c for c in delta[key] if c in ALL_CARRIERS] + named
    # a bare "both" answers whichever slot is still open, in the order we asked
    if re.fullmatch(r"\W*both\W*", t):
        for w in delta["window_changes"]:
            for k in ("target", "direction"):
                if w[k] is None:
                    w[k] = "both"
                    return delta
        if delta.get("intermodal") and not delta.get("intermodal_rates"):
            delta["intermodal_rates"] = "both"
    return delta


def _merge(prior: dict, new: dict) -> dict:
    out = dict(prior)
    out["window_changes"] = prior["window_changes"] + new["window_changes"]
    for k in ("intermodal", "intermodal_rates", "max_stops"):
        if new[k] is not None:
            out[k] = new[k]
    for k in ("exclude_carriers", "include_carriers"):
        out[k] = prior.get(k, []) + new[k]
    out["out_of_scope"] = prior["out_of_scope"] + new["out_of_scope"]
    return out
