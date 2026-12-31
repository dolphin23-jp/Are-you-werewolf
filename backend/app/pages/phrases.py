"""Use reviewed public lines as language, never as facts about the current game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.ai.board_signals import speakers
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage
from app.pages.dialogue import answer_question, defend
from app.pages.phrasebook import ARCHIVES, LINES

if TYPE_CHECKING:
    from app.pages.bots import Bots


class PhraseBook:
    def __init__(self) -> None:
        self.used: set[str] = set()
        self.sources: list[dict[str, str]] = []
        self.subjects: dict[str, str] = {}
        self.raised: set[tuple[int, str, str]] = set()

    def first(self, day: int, topic: str, target: str) -> bool:
        """Limit recurring lines of questioning to one request per target per day."""
        key = (day, topic, target)
        if key in self.raised:
            return False
        self.raised.add(key)
        return True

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
        message_id = f"m{bots.state.next_message_number}"
        if topic in ("suspect", "vote", "reply", "ask"):
            self.subjects[message_id] = players[-1]
        self.sources.append(
            {
                "message_id": message_id,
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
    start = len(book.sources)
    line = _compose(bots, pid, target, reply)
    # Direct questions can legitimately have identical factual answers.
    if reply and reply.author_id == "p0":
        return line
    spoken = {
        m.content
        for m in bots.state.chat_log
        if m.day == bots.state.day and m.channel == ChatChannel.PUBLIC
    }
    if line in spoken:
        # Keep the attribution list accurate even when choosing a substitute.
        del book.sources[start:]
        line = book.pick(bots, "suspect", target)
        if line in spoken:
            line += book.pick(bots, "ask", target)
    return line


def _compose(bots: Bots, pid: str, target: str, reply: ChatMessage | None) -> str | None:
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
        answer = answer_question(state, pid, target, reply, book.subjects, calls)
        if answer:
            return answer
        if any(word in reply.content for word in ("誰に投票", "投票先", "誰を吊", "誰に入れ")):
            return book.pick(bots, "vote", target)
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
        defense = defend(state, pid)
        if defense and any(r.target_id == pid and r.is_werewolf for r in today):
            return defense
        for result in today:
            if result.target_id == pid and not result.is_werewolf:
                return book.pick(bots, "got_white", result.claimant_id)
    if blacks:
        claimant = blacks[0].claimant_id
        if book.first(state.day, "black", target):
            if any(r.target_id == target and not r.is_werewolf for r in today):
                return f"{name}の判定が割れてる。二人の占い理由を比べたいな。"
            if claimant != pid:
                return book.pick(bots, "black", target, claimant)
            return book.pick(bots, "vote", target) + book.pick(bots, "pressure", target)
        # Once someone has asked for a defence, follow the lead back to the
        # claimant or discuss the ballot instead of parroting the challenge.
        if claimant != pid and not has_plan:
            if book.first(state.day, "result", claimant):
                return book.pick(bots, "result", claimant, target)
            if not any(
                m.author_id == target and m.day == state.day and m.channel == ChatChannel.PUBLIC
                for m in state.chat_log
            ):
                if book.first(state.day, "wait", target):
                    return book.pick(bots, "wait", target)
            seers = [c.player_id for c in state.co_declarations if c.claimed_role == RoleName.SEER]
            if pid not in seers and book.first(state.day, "verify", target):
                return book.pick(bots, "verify") + book.pick(bots, "suspect", target)
            if len(seers) > 1 and book.first(state.day, "compare", claimant):
                others = "、".join(state.players[p].name for p in seers if p != claimant)
                return f"{others}は、対抗の{name}黒をどう見る？"
        return book.pick(bots, "vote", target)
    if has_plan:
        return book.pick(bots, "vote", target)
    reports = [r for r in today if r.claimant_id == target]
    if reports and book.first(state.day, "result", target):
        return book.pick(bots, "result", target, reports[-1].target_id)
    if previous and bots.rng.random() < 0.6:
        return book.pick(bots, "ballot", target, previous[-1].target_id)
    if target in calls:
        return book.pick(bots, "question", target)
    if any(r.target_id == target for r in today):
        return book.pick(bots, "ask", target)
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
