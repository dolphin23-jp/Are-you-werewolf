"""Named suggestions in the private wolf chat, independent of resolved attacks."""

from __future__ import annotations

import re
from typing import Literal

from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatMessage, GameState

Intent = Literal["retract", "avoid", "suggest", "ask", "other"]


def pack_intent(state: GameState, message: ChatMessage) -> tuple[Intent, str | None]:
    """Read the same explicit requests for the night log and the Pages adviser."""
    text = re.sub(r"\s+", "", message.content)
    if re.fullmatch(r"(?:襲撃先?|噛み先?|提案)(?:の提案)?(?:を)?撤回(?:します)?[。！!]*", text):
        return "retract", None
    if state.day > 0 and state.phase == Phase.NIGHT:
        for pid, seat in state.players.items():
            if pid != message.author_id and re.fullmatch(
                re.escape(seat.name) + r"(?:にしよう|でいこう|に賛成)[。！!]*", text
            ):
                return "suggest", pid
    if not re.search("襲|噛|かみ先|かもう", text):
        return "other", None
    target = next(
        (
            pid
            for pid, player in sorted(state.players.items(), key=lambda item: -len(item[1].name))
            if pid != message.author_id
            and re.search(
                rf"(?:襲撃(?:候補|先)?|噛み先)(?:は|に|[:：]){re.escape(player.name)}"
                rf"|{re.escape(player.name)}(?:さん)?(?:を|に|から|は)?(?:襲|噛|かもう)",
                text,
            )
        ),
        None,
    )
    if re.search("やめ|以外|避け|ないで|噛まない|襲わない|反対", text):
        return "avoid", target
    return ("suggest", target) if target else ("ask", None)


def record_pack_suggestion(state: GameState, message: ChatMessage) -> None:
    # At dawn D the engine has not yet advanced to the coming discussion D+1.
    day = state.day + (state.phase == Phase.DAWN)
    if day == 0 or state.phase == Phase.GAME_OVER:
        return
    intent, target = pack_intent(state, message)
    key = (day, message.author_id)
    if intent == "retract" or (intent == "avoid" and state.pack_candidates.get(key) == target):
        state.pack_candidates.pop(key, None)
    elif intent == "suggest" and target:
        seat = state.players[target]
        if seat.alive and seat.role != RoleName.WEREWOLF:
            state.pack_candidates[key] = target
