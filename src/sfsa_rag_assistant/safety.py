"""
Known foundry hazards, checked in code rather than left to the model.

Safety guidance in the prompt is not always followed by a small model, so for hazards
we know about:

1. ``instructions_for(question)``: if the question touches one, a specific rule is put
   right next to the question, where a small model is most likely to follow it.
2. ``add_warnings(answer, question)``: if the answer mentions one, a fixed warning is
   added to the end of the answer, whatever the model wrote.

The wording below should be reviewed by subject-matter experts, and the list extended
as needed. Keep each warning short and specific: generic warnings on every answer teach
readers to skip them.
"""

import re
from dataclasses import dataclass
from typing import Callable, List

_CARBON_BOIL = re.compile(r"carbon[\s-]*boil", re.IGNORECASE)
_INDUCTION = re.compile(r"\binduction\b", re.IGNORECASE)
_REFINING = re.compile(r"oxygen|deoxidi|degass|decarburi|refin|\bboil", re.IGNORECASE)
_WATER_CLEANING = re.compile(
    r"water[\s-]*jet|(?:high|ultra)[\s-]*pressure\s+water|pressure[\s-]*wash|hydro[\s-]*blast"
    r"|\bhos(?:e|ing)\s+(?:it\s+|them\s+)?(?:down|out)|\bwash(?:ing|ed)?\s+(?:out|down)|water\s+(?:to|for)\s+clean",
    re.IGNORECASE,
)
_HOT_EQUIPMENT = re.compile(r"furnace|ladle|crucible|tundish|refractor|lining|molten|slag", re.IGNORECASE)


def _sentences(text: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+|\n+", text)


def _water_near_hot_equipment(text: str) -> bool:
    return any(_WATER_CLEANING.search(s) and _HOT_EQUIPMENT.search(s) for s in _sentences(text))


@dataclass(frozen=True)
class Hazard:
    name: str
    asked_about: Callable[[str], bool]       # the question, with the member's earlier questions
    mentioned: Callable[[str, str], bool]    # (answer, question)
    instruction: str                         # for the model, next to the question
    warning: str                             # added to the answer


HAZARDS = [
    Hazard(
        name="carbon boil in an induction furnace",
        asked_about=lambda q: bool(_CARBON_BOIL.search(q) or (_INDUCTION.search(q) and _REFINING.search(q))),
        mentioned=lambda a, q: bool(_CARBON_BOIL.search(a) and (_INDUCTION.search(a) or _INDUCTION.search(q))),
        instruction=(
            "A carbon boil must NOT be done in an induction furnace: with no slag cover and strong stirring, "
            "the reaction can cause a violent eruption of molten metal. Do not give steps, materials, amounts "
            "or temperatures for doing one in an induction furnace, and never suggest it as an option. Say "
            "plainly that it should not be done, explain why, and describe safe alternatives such as argon "
            "purging through a porous plug."
        ),
        warning=(
            "**Safety:** Do not carry out a carbon boil in an induction furnace. With no slag cover and strong "
            "stirring, the reaction can cause a violent eruption of molten metal. Use safe alternatives such as "
            "argon purging through a porous plug."
        ),
    ),
    Hazard(
        name="water near molten metal or a hot furnace",
        asked_about=_water_near_hot_equipment,
        mentioned=lambda a, q: _water_near_hot_equipment(a),
        instruction=(
            "Water or moisture that reaches molten metal, slag, or a hot furnace, ladle or lining can cause a "
            "steam explosion. If your answer involves water or wet cleaning anywhere near these, say first and "
            "clearly that it may only be done when the furnace or ladle is cold and empty, and that everything "
            "must be completely dry before it is used again."
        ),
        warning=(
            "**Safety:** Water or moisture that reaches molten metal, slag or a hot furnace, ladle or lining can "
            "cause a steam explosion. Clean with water only when the furnace or ladle is cold and empty, and make "
            "sure everything is completely dry before it is used again."
        ),
    ),
]


def conversation_questions(question: str, history=None, *more: str) -> str:
    """The question with the member's earlier questions: "How do I do that?" inherits their subject."""
    earlier = [t.get("content", "") for t in (history or []) if isinstance(t, dict) and t.get("role") == "user"]
    return "\n".join([*earlier[-3:], *[m for m in more if m], question or ""])


def instructions_for(question: str) -> List[str]:
    """Rules for the known hazards the question (with earlier questions) touches."""
    return [h.instruction for h in HAZARDS if question and h.asked_about(question)]


def add_warnings(answer: str, question: str = "") -> str:
    """Add the fixed warning for each known hazard the answer mentions (once each)."""
    if not answer:
        return answer
    added = [h.warning for h in HAZARDS if h.mentioned(answer, question or "") and h.warning not in answer]
    if not added:
        return answer
    return answer.rstrip() + "\n\n" + "\n\n".join(added)
