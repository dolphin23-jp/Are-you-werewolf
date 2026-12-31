"""Replay a quiet opening across seeds, without a model or hidden information.

Use python -m scripts.check_social_chat from backend. This measures optional
turn opportunities, not model behaviour, persuasive success or a human rate.
"""

from collections import Counter

from app.ai.personalities import assign_personalities
from app.ai.social import Aside, SocialTable, public_today
from app.ai.social_text import offline_line
from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.state import ChatChannel, ChatMessage


def sample(count: int = 1000) -> Counter[str]:
    ids = [f"p{i}" for i in range(16)]
    # Same 16 living speakers as a normal first day, same neutral public prefix.
    specs = [PlayerSpec(pid, f"席{i}", False) for i, pid in enumerate(ids + ["p16"])]
    state = GameController("check", specs, seed=1).state
    state.day, state.phase = 1, Phase.DISCUSSION
    state.players["p16"].alive = False
    results: Counter[str] = Counter()
    for seed in range(count):
        table = SocialTable(seed)
        people = assign_personalities(ids, seed)
        state.chat_log.clear()

        def post(pid: str, text: str, cue: Aside | None = None, table: SocialTable = table) -> None:
            msg = ChatMessage(
                f"m{len(state.chat_log) + 1}",
                pid,
                text,
                ChatChannel.PUBLIC,
                1,
                cue.source.message_id if cue and cue.source else None,
            )
            state.chat_log.append(msg)
            if cue:
                table.posted(state, msg, cue)

        for pid in ids:
            post(pid, "今日はグレランで")
        post("p0", "朝ごはん係って誰だっけ", Aside("start", "", 16))
        kind = "ignored"
        for _ in range(2):
            # The scheduled speakers in between say nothing about the aside.
            post("p14", "把握")
            post("p15", "了解")
            pick = table.choose(state, public_today(state), people, ids)
            if not pick:
                break
            actor, turn = pick
            if not turn.source:
                break
            line = offline_line(turn.kind, people[actor].name, turn.source.content, str(seed))
            if not turn.valid(line, state, actor):
                break
            post(actor, line, turn)
            kind = turn.kind
            if turn.kind == "probe":
                break
        results[kind] += 1
    return results


if __name__ == "__main__":
    print(dict(sample()))
