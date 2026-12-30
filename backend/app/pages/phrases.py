"""Use reviewed public lines as language, never as facts about the current game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.ai.board_signals import speakers
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage
from app.pages.phrasebook import ARCHIVES, LINES

if TYPE_CHECKING:
    from app.pages.bots import Bots


class PhraseBook:
    def __init__(self) -> None:
        self.used: set[str] = set()
        self.sources: list[dict[str, str]] = []

    def pick(self, bots: Bots, topic: str, *players: str) -> str:
        pool = LINES[topic]
        unused = [entry for entry in pool if entry[2] not in self.used]
        if not unused:
            self.used.difference_update(line for _, _, line in pool)
        archive, source_id, pattern = bots.rng.choice(unused or pool)
        self.used.add(pattern)
        # Substitute name slots once: a nickname may itself contain an ＠.
        parts = pattern.split("＠")
        line = parts[0]
        for player, tail in zip(players, parts[1:], strict=False):
            name = bots.state.players[player].name
            if name == "あなた" or name.endswith("さん"):
                tail = tail.removeprefix("さん")
            line += name + tail
        self.sources.append(
            {
                "message_id": f"m{bots.state.next_message_number}",
                "archive": ARCHIVES[archive],
                "original_message_id": source_id,
                "topic": topic,
            }
        )
        return line


def render_line(bots: Bots, pid: str, target: str, reply: ChatMessage | None) -> str | None:
    book = bots.book
    if book is None:
        return None
    state = bots.state
    name = state.players[target].name
    today = [
        r for r in state.public_result_claims if r.day == state.day and r.result_type == "seer"
    ]
    blacks = [r for r in today if r.target_id == target and r.is_werewolf]
    previous = [v for v in state.vote_records if v.day == state.day - 1 and v.voter_id == target]
    calls = speakers(state, pid, revised=True)
    has_plan = any(
        m.day == state.day and m.author_id == pid and m.channel == ChatChannel.PUBLIC
        for m in state.chat_log
    )
    if reply:
        if "占い師を信じてる" in reply.content:
            return None  # The standard answer refers to the actual CO list.
        if any(why in reply.content for why in ("なぜ", "どうして", "理由", "なんで")):
            # Give a public justification. Never verbalize a private role score.
            if blacks:
                claimant = state.players[blacks[0].claimant_id].name
                return f"{claimant}が{name}に黒を出したから。反論も聞いておきたい。"
            for author, (proposed, _) in calls.items():
                if proposed == target:
                    return f"{state.players[author].name}の吊り提案で{name}が気になったよ。"
            if previous:
                other = state.players[previous[-1].target_id].name
                return f"{name}が昨日{other}に入れたのが引っかかってる。"
            return f"まだ決め手はないよ。{name}が誰を疑っているのか聞いてみたい。"
        if reply.author_id in calls and calls[reply.author_id][0] != target:
            return book.pick(bots, "question", reply.author_id) + book.pick(bots, "vote", target)
        if reply.author_id != target and state.players[reply.author_id].name == "あなた":
            answer = book.pick(bots, "suspect", target)
        elif reply.author_id != target:
            answer = book.pick(bots, "reply", reply.author_id, target)
        else:
            answer = book.pick(bots, "vote", target)
        if blacks:
            answer += f"{name}に黒が出ているのが気になる。"
        elif previous:
            other = state.players[previous[-1].target_id].name
            answer += f"昨日の{other}への票をどう見る？"
        return answer

    # Never inherit a previous game's role, name, verdict or ballot. Public claims
    # remain claims even when the speaker would like them to be believed.
    if not has_plan:
        for result in today:
            if result.target_id == pid:
                if not result.is_werewolf:
                    return book.pick(bots, "got_white", result.claimant_id)
                if state.players[pid].role == RoleName.VILLAGER:
                    return book.pick(bots, "defend", result.claimant_id)
    if blacks:
        if len({r.is_werewolf for r in today if r.target_id == target}) > 1:
            return None  # Explicitly flag the split judgment.
        if not has_plan and blacks[0].claimant_id != pid and bots.rng.random() < 0.4:
            return book.pick(bots, "black", target, blacks[0].claimant_id)
        return book.pick(bots, "vote", target) + book.pick(bots, "pressure", target)
    if has_plan:
        return book.pick(bots, "vote", target)
    reports = [r for r in today if r.claimant_id == target]
    if reports:
        return book.pick(bots, "result", target, reports[-1].target_id)
    if previous and bots.rng.random() < 0.6:
        return book.pick(bots, "ballot", target, previous[-1].target_id)
    if target in calls:
        return book.pick(bots, "question", target)
    if any(r.target_id == target for r in today):
        return None
    lines = [
        m.content
        for m in state.chat_log
        if m.day == state.day and m.channel == ChatChannel.PUBLIC and m.author_id == target
    ]
    if any(c.player_id == target for c in state.co_declarations):
        return book.pick(bots, "ask", target)
    if lines and sum(map(len, lines)) < 20:
        return book.pick(bots, "quiet", target) + book.pick(bots, "ask", target)
    if state.day == 1 and not any(r.is_werewolf for r in today) and bots.rng.random() < 0.3:
        return book.pick(bots, "opening") + book.pick(bots, "ask", target)
    if bots.rng.random() < 0.5:
        return book.pick(bots, "ask", target)
    return book.pick(bots, "suspect", target)
