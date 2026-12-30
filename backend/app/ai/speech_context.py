"""Observable context for optional discussion turns, shared with archive fitting."""

import re

from app.engine.roles import RoleName as R
from app.engine.state import ChatMessage, GameState


def situation(
    day: int, seats: int, claim: R | None, name: str, recent: list[str], turns: int
) -> str:
    phase = "first" if day == 1 else "late" if seats <= 6 else "middle"
    position = (
        {R.SEER: "seer", R.MEDIUM: "medium", R.FREEMASON: "shared", R.HUNTER: "hunter"}.get(
            claim, "other"
        )
        if claim
        else "other"
    )
    if name and any(name in text for text in recent):
        event = "named"
    elif turns < seats:
        event = "opening"
    elif any(re.search("指定|吊り|吊る|吊ろ|決め打|グレラン", text) for text in recent):
        event = "vote"
    else:
        event = "free"
    return f"{phase}/{position}/{event}"


def response_biases(
    state: GameState, pid: str, lines: list[ChatMessage]
) -> tuple[float, float, float, float, float]:
    """Half the observed difference; context never overrules required actions."""
    from app.ai.pressure_rates import WEIGHTS
    from app.ai.reaction_context import adjusted, context, refined
    from app.ai.reaction_rates import DELTAS
    from app.ai.speech_rates import RATES

    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    recent = ["".join(m.content.split()) for m in lines[-6:] if m.author_id != pid]
    key = situation(
        state.day,
        len(state.alive_ids()),
        claims.get(pid),
        "".join(state.players[pid].name.split()),
        recent,
        len(lines),
    )
    base = RATES[key.split("/")[0]]
    events, tags = context(state, pid, lines)
    local = refined(adjusted(RATES.get(key, base), events, DELTAS), tags, WEIGHTS)

    def shift(i: int) -> float:
        return max(-0.08, min(0.08, (local[i] - base[i]) * 0.5))

    return shift(0), shift(1), shift(2), shift(4), local[5]


def tendencies(
    state: GameState, pid: str, lines: list[ChatMessage]
) -> tuple[float, float, float, float]:
    return response_biases(state, pid, lines)[:4]
