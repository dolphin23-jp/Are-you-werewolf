"""Use reviewed public lines as language, never as facts about the current game."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from app.ai.board_signals import speakers
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, DeathCause, VoteRecord
from app.pages import voices
from app.pages.dialogue import address, answer_question, defend
from app.pages.phrasebook import ARCHIVES, LINES

if TYPE_CHECKING:
    from app.pages.bots import Bots


class PhraseBook:
    def __init__(self, seed: int | None = None) -> None:
        # Extra wording choices must not reroll the bluff, turn order or ballot.
        self.rng = random.Random(f"voices-{seed}")
        self.patterns: list[dict[str, str]] = []
        self.used: set[str] = set()
        self.proposals: dict[str, str] = {}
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

    def say(self, bots: Bots, pid: str, topic: str, *values: str | int) -> str:
        message_id = f"m{bots.state.next_message_number}"
        self.patterns.append({"message_id": message_id, "topic": topic, "tone": voices.tone(pid)})
        if values and isinstance(values[0], str):
            self.subjects[message_id] = values[0]
            if topic in voices.BALLOT_TOPICS:
                self.proposals[message_id] = values[0]
        args = (address(bots.state, pid, v) if isinstance(v, str) else str(v) for v in values)
        return voices.render(pid, topic, *args)

    def respond_to_call(self, bots: Bots, pid: str) -> ChatMessage | None:
        """Occasionally engage with a recent AI proposal, after explicit questions."""
        state = bots.state
        if self.rng.random() >= voices.profile(state.day, len(state.alive_ids())).reply:
            return None
        for m in reversed(state.chat_log[-5:]):
            if m.day != state.day:
                break
            if (
                m.author_id != pid
                and m.channel == ChatChannel.PUBLIC
                and m.message_id in self.proposals
                and m.message_id not in bots.answered
            ):
                bots.answered.add(m.message_id)
                return m
        return None

    def report_comment(self, bots: Bots, pid: str, target: str, black: bool, role: RoleName) -> str:
        state = bots.state
        if role == RoleName.SEER and not state.players[target].alive:
            return self.say(bots, pid, "overlap")
        for report in reversed(state.public_result_claims):
            if (
                report.claimant_id != pid
                and report.target_id == target
                and report.result_type == role.value
            ):
                if report.is_werewolf != black or self.rng.random() < 0.5:
                    topic = "concur" if report.is_werewolf == black else "disagree"
                    return self.say(bots, pid, topic, report.claimant_id)
                break
        return ""

    def pick(self, bots: Bots, topic: str, *players: str, speaker: str | None = None) -> str:
        pool = LINES[topic]
        unused = [entry for entry in pool if entry[2] not in self.used]
        if not unused:
            self.used.difference_update(line for _, _, line in pool)
        options = unused or pool
        if speaker and topic == "vote":
            # Keep the register even after exhausting that voice’s archived lines.
            def register(line: str) -> voices.Tone:
                if "です" in line or "ます" in line:
                    return "polite"
                return "brief" if len(line) <= 11 else "plain"

            preferred = [x for x in pool if register(x[2]) == voices.tone(speaker)]
            options = [x for x in preferred if x in options] or preferred or options
            if preferred and all(x[2] in self.used for x in preferred):
                self.used.difference_update(x[2] for x in preferred)
        archive, source_id, pattern = bots.rng.choice(options)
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
        if topic == "vote":
            self.proposals[message_id] = players[0]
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
    start, extra = len(book.sources), len(book.patterns)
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
        del book.patterns[extra:]
        book.proposals.pop(f"m{bots.state.next_message_number}", None)
        line = book.pick(bots, "suspect", target)
        if line in spoken:
            line += book.pick(bots, "ask", target)
    return line


def _overnight(bots: Bots, book: PhraseBook, pid: str) -> str:
    """Only use public deaths, never distinguish a bite from a curse."""
    state = bots.state
    if state.day <= 1 or (state.day, "morning", "") in book.raised:
        return ""
    lost = [
        d.player_id
        for d in state.death_records
        if d.day == state.day - 1 and d.cause != DeathCause.EXECUTED
    ]
    args: tuple[str, ...]
    if not lost:
        topic, args = "no_death", ()
    elif len(lost) > 1:
        topic, args = "double_death", ()
    else:
        victim = lost[0]
        claims = {c.player_id: c.claimed_role for c in state.co_declarations}
        claim = claims.get(victim)
        if claim in (RoleName.SEER, RoleName.MEDIUM, RoleName.FREEMASON):
            topic = {
                RoleName.SEER: "lost_seer",
                RoleName.MEDIUM: "lost_medium",
                RoleName.FREEMASON: "lost_shared",
            }[claim]
            args = (victim,)
        else:
            vote = next(
                (
                    v
                    for v in reversed(state.vote_records)
                    if v.day == state.day - 1 and v.voter_id == victim
                ),
                None,
            )
            if not vote:
                return ""
            topic, args = "last_vote", (victim, vote.target_id)
    book.first(state.day, "morning", "")
    return book.say(bots, pid, topic, *args)


def _ballot_line(
    bots: Bots,
    book: PhraseBook,
    pid: str,
    target: str,
    previous: list[VoteRecord],
    *,
    question: bool,
) -> str:
    """Describe an observed vote or change. Do not assume a motive."""
    first, last = previous[0].target_id, previous[-1].target_id
    if first != last:
        return book.say(bots, pid, "switch_ask" if question else "switch", target, first, last)
    if question:
        return book.pick(bots, "ballot", target, last)
    if len(previous) > 1 and all(v.target_id == first for v in previous):
        return book.say(bots, pid, "steady", target, first)
    if last == pid:
        return book.say(bots, pid, "returned", target)
    mine = next(
        (
            v.target_id
            for v in reversed(bots.state.vote_records)
            if v.day == bots.state.day - 1 and v.voter_id == pid
        ),
        None,
    )
    if mine == last:
        return book.say(bots, pid, "same_vote", target, last)
    if mine is not None:
        return book.say(bots, pid, "different_vote", target, mine, last)
    return ""


def _read(bots: Bots, book: PhraseBook, pid: str, target: str) -> str:
    """Build an observation about this candidate from the visible table."""
    state = bots.state
    day = state.day
    options: list[tuple[str, str | int]] = []
    reports = [r for r in state.public_result_claims if r.result_type == "seer"]
    received = [r for r in reports if r.target_id == target]
    if not received and reports and not any(c.player_id == target for c in state.co_declarations):
        options.append(("gray", target))
    for r in received:
        if r.claimant_id != pid and r.day < day:
            options.append(("prior_black" if r.is_werewolf else "prior_white", r.claimant_id))
    if any(r.claimant_id == target and r.target_id == pid and not r.is_werewolf for r in reports):
        options.append(("backed_me", target))
    votes = [v for v in state.vote_records if v.day == day - 1]
    if votes:
        last = {v.voter_id: v.target_id for v in votes}
        count = sum(v.round == 1 and v.target_id == target for v in votes)
        if count >= 2:
            options.append(("lead", count))
        if not count:
            options.append(("no_votes", target))
        if last.get(pid) == target:
            options.append(("repeat", target))
        lost = last.get(target)
        if lost and any(
            d.day == day - 1 and d.player_id == lost and d.cause != DeathCause.EXECUTED
            for d in state.death_records
        ):
            options.append(("vote_for_lost", lost))
    book.rng.shuffle(options)
    for topic, arg in options:
        if book.first(day, topic, ""):
            return book.say(bots, pid, topic, target, arg)
    return ""


def _compose(bots: Bots, pid: str, target: str, reply: ChatMessage | None) -> str | None:
    book = bots.book
    if book is None:
        return None
    state, roll = bots.state, book.rng.random
    day, alive = state.day, len(state.alive_ids())
    rates = voices.profile(day, alive)
    today = [r for r in state.public_result_claims if r.day == day and r.result_type == "seer"]
    blacks = [r for r in today if r.target_id == target and r.is_werewolf]
    whites = [r for r in today if r.target_id == target and not r.is_werewolf]
    previous = [v for v in state.vote_records if v.day == day - 1 and v.voter_id == target]
    calls = speakers(state, pid, revised=True)
    messages = [m for m in state.chat_log if m.day == day and m.channel == ChatChannel.PUBLIC]
    has_plan = any(m.author_id == pid for m in messages)
    lines = [m.content for m in messages if m.author_id == target]

    def say(topic: str, *args: str | int) -> str:
        return book.say(bots, pid, topic, *args)

    def vote() -> str:
        # Vary the wording without turning observations or questions into promises.
        if roll() < 0.60:
            choices = ["vote_pick", "vote_push", "vote_short"]
            if alive <= 6:
                choices.append("vote_late")
            else:
                choices.append("vote_open")
            book.rng.shuffle(choices)
            for topic in choices:
                if book.first(day, topic, voices.tone(pid)):
                    return say(topic, target)
        return book.pick(bots, "vote", target, speaker=pid)

    if reply:
        proposal = book.proposals.get(reply.message_id)
        if proposal is not None and reply.author_id != "p0":
            if proposal == pid:
                return say("self_vote", reply.author_id)
            return say("not_alone" if proposal == target else "other_plan", target)
        answer = answer_question(state, pid, target, reply, book.subjects, calls)
        if answer:
            return answer
        if any(word in reply.content for word in ("誰に投票", "投票先", "誰を吊", "誰に入れ")):
            return vote()
        if reply.author_id in calls and calls[reply.author_id][0] != target:
            return book.pick(bots, "question", reply.author_id) + vote()
        if reply.author_id != target and roll() < 0.55:
            return say("reply", target)
        if reply.author_id != target and state.players[reply.author_id].name == "あなた":
            answer = book.pick(bots, "suspect", target)
        elif reply.author_id != target:
            answer = book.pick(bots, "reply", reply.author_id, target)
        else:
            answer = vote()
        if blacks:
            answer += say("black", target)
        return answer

    if not has_plan:
        if any(r.target_id == pid and r.is_werewolf for r in today):
            defense = defend(state, pid)
            if defense:
                return defense
        for result in today:
            if result.target_id == pid and not result.is_werewolf:
                if roll() < 0.6:
                    return say("self_white", result.claimant_id)
                return book.pick(bots, "got_white", result.claimant_id)
    if blacks:
        claimant = blacks[0].claimant_id
        if book.first(day, "black", target):
            if whites:
                return say("split", target)
            if claimant != pid:
                if any("偽物" in line or "反論" in line or "反対" in line for line in lines):
                    return say("defended", target, claimant)
                if roll() < 0.7:
                    return say("pressure", target, claimant)
                return book.pick(bots, "black", target, claimant)
            return say("own_black", target) + vote()
        if claimant != pid and not has_plan:
            if state.players[claimant].alive and book.first(day, "result", claimant):
                return say("result_reason", claimant, target)
            if not lines and book.first(day, "wait", target):
                return book.pick(bots, "wait", target)
            if book.first(day, "verify", target):
                if any(
                    c.claimed_role == RoleName.MEDIUM and state.players[c.player_id].alive
                    for c in state.co_declarations
                ):
                    return book.pick(bots, "verify") + book.pick(bots, "suspect", target)
                return say("black", target)
        return vote() if roll() < rates.short else say("black", target) + vote()

    # The archive shares are soft choices for optional discussion. A queued
    # question, a public result or a defence always takes precedence.
    if not has_plan and roll() < rates.overnight:
        morning = _overnight(bots, book, pid)
        if morning:
            return morning

    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = [p for p, r in claims.items() if r == RoleName.SEER and state.players[p].alive]
    reports = [r for r in today if r.claimant_id == target]
    if reports and not has_plan and book.first(day, "result", target):
        if roll() < 0.5:
            return say("result_reason", target, reports[-1].target_id)
        return book.pick(bots, "result", target, reports[-1].target_id)
    if not has_plan and whites and book.first(day, "white", target):
        if len(whites) > 1:
            return say("same_white", target)
        if whites[0].claimant_id != pid:
            return say("white", target, whites[0].claimant_id)
    if not has_plan and day == 1 and roll() < 0.55:
        if len(seers) > 1 and book.first(day, "seers", ""):
            return say("compare_seers", len(seers))
        if len(seers) == 1 and pid not in seers and book.first(day, "seers", ""):
            return say("one_seer", seers[0])
        if list(claims.values()).count(RoleName.MEDIUM) > 1 and book.first(day, "mediums", ""):
            return say("two_mediums")
        if any(p.confirmed for p in state.freemason_partner_claims) and book.first(day, "pair", ""):
            return say("pair")
        if not any(r.is_werewolf for r in today) and book.first(day, "first_votes", ""):
            return say("first_votes") if roll() < rates.short else book.pick(bots, "opening")
    if alive <= 6 and roll() < 0.35 and book.first(day, "endgame", ""):
        return say("final_three") if alive == 3 else say("late", alive)
    if previous and roll() < rates.ballot + rates.comparison and book.first(day, "ballot", target):
        observation = _ballot_line(
            bots, book, pid, target, previous, question=not has_plan and roll() < 0.35
        )
        if observation:
            return observation + vote() if has_plan else observation
    if not has_plan and roll() < 0.4:
        # Distinguish an actual flip from two identical reports. Only comment
        # on the public version of the person executed yesterday.
        executed = {
            d.player_id
            for d in state.death_records
            if d.day == day - 1 and d.cause == DeathCause.EXECUTED
        }
        medium = [
            r
            for r in state.public_result_claims
            if r.result_type == "medium" and r.day == day and r.target_id in executed
        ]
        if medium and book.first(day, "medium", ""):
            r = medium[-1]
            if len({v.is_werewolf for v in medium}) > 1:
                return say("medium_split", r.target_id)
            return say(
                "medium_black" if r.is_werewolf else "medium_white", r.claimant_id, r.target_id
            )
    if has_plan:
        if roll() < rates.short:
            return vote()
        if sum(p == target for p, _ in calls.values()) >= 2 and book.first(day, "crowd", target):
            return say("crowd", target) + vote()
        detail = _read(bots, book, pid, target)
        if detail:
            return detail + vote()
        if alive <= 6 and book.first(day, "late_check", target):
            return say("late_check", target) + vote()
        if target in calls and book.first(day, "push", target):
            return say("push", target, calls[target][0]) + vote()
        return vote()
    if target in calls and book.first(day, "push", target):
        if roll() < rates.question:
            return book.pick(bots, "question", target)
        return say("push", target, calls[target][0])
    if roll() < rates.question and book.first(day, "ask", target):
        return say("ask", target) if roll() < 0.5 else book.pick(bots, "ask", target)
    if (
        len(messages) >= alive // 2
        and not lines
        and roll() < 0.25
        and book.first(day, "waiting", "")
    ):
        return say("waiting", target)
    if (
        len(lines) == 1
        and target not in claims
        and len(lines[0]) < 20
        and book.first(day, "quiet", "")
    ):
        return say("quiet", target)
    if (
        len(seers) == 2
        and pid not in seers
        and roll() < rates.comparison
        and book.first(day, "compare", "")
    ):
        return say("two_claims", *seers)
    if seers and roll() < 0.16 and book.first(day, "gray_count", ""):
        reported = {r.target_id for r in state.public_result_claims if r.result_type == "seer"}
        return say("gray_count", len(set(state.alive_ids()) - set(claims) - reported))
    detail = _read(bots, book, pid, target)
    if detail:
        return detail
    if day == 1 and book.first(day, "first", target):
        return say("first" if roll() < 0.5 else "first_read", target)
    if alive <= 6 and book.first(day, "late_check", target):
        return say("late_check", target)
    if roll() < 0.5:
        return say("suspect" if roll() < 0.5 else "check", target)
    return book.pick(bots, "suspect", target)
