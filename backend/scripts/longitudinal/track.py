"""Longitudinal offline comparison of six persistent observers of a fixed seat."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from analyze import clean, parse, save
from cohorts import norm, read

from app.ai.board_signals import proposals
from app.ai.reasoning.belief.engine import BeliefEngine
from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import GenericVillagerPerspective
from app.ai.reasoning.solver.queries import build_solver
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import (
    ChatChannel,
    ChatMessage,
    DeathRecord,
    GameState,
    PlayerState,
    VoteRecord,
)
from app.engine.state import DeathCause as D


def kill(s, p, cause, day):
    s.death_records.append(DeathRecord(p, cause, day))
    v = s.players[p]
    v.alive = False
    v.death_day = day
    v.death_cause = cause


def declarations(s, msgs, ids, last):
    seen = {c.player_id: c.claimed_role for c in s.co_declarations}
    for i, (author, text) in enumerate(msgs):
        pid = ids[author]
        t = norm(text)
        m = re.match(r"^(?:おはよう[。!、]?)?[【「!]*(占い?師?|霊能|霊媒|共有者?|狩人)CO", t)
        if not m:
            continue
        role = {"占": R.SEER, "霊": R.MEDIUM, "共": R.FREEMASON, "狩": R.HUNTER}[m[1][0]]
        tag = f"{s.day}-{i}"
        if seen.get(pid) != role:
            s.append_speech_event(pid, E.ROLE_CLAIM, role=role, source_message_id=tag)
            seen[pid] = role
        if role not in (R.SEER, R.MEDIUM):
            continue
        rest = t[m.end() :].lstrip("】!、:。")
        result = re.match(r"(.{0,22}?)([〇○◯●])", rest)
        if not result:
            continue
        target = result[1].rstrip("はさん→:、")
        matches = [v for name, v in ids.items() if norm(name) == result[1] or norm(name) == target]
        if role == R.MEDIUM and last and (not result[1] or matches == [last]):
            matches = [last]
        if len(matches) != 1 or matches[0] == pid or (role == R.MEDIUM and matches[0] != last):
            continue
        s.append_speech_event(
            pid,
            E.ABILITY_RESULT,
            role=role,
            target_id=matches[0],
            result_is_werewolf=result[2] == "●",
            source_message_id=tag,
            referenced_day=s.day - 1,
        )


def propagate(previous, outlook, stubbornness):
    """One execution and one night between votes. Impossible branches stay absent."""
    if not previous:
        return outlook
    weights = []
    for x in outlook.scenarios:
        mass = sum(
            prob
            for (w, f, m), prob in previous.items()
            if 0 <= w - x.wolves <= 1 and x.fox <= f and x.mad <= m
        )
        # Temper the carry: the engine already sees public history.
        weights.append(x.weight * (0.1 + mass) ** (0.4 * stubbornness))
    total = sum(weights)
    return replace(
        outlook,
        scenarios=tuple(
            replace(x, weight=v / total) for x, v in zip(outlook.scenarios, weights, strict=True)
        ),
    )


class Track:
    def __init__(self, p, view, traits):
        self.b = BeliefEngine(p, view, traits)
        self.ballots = {}
        self.worlds = {}
        self.trace = []

    def decide(self, s, solver, obs):
        b = self.b
        p = b.state.player_id
        assert all(v.day < s.day and v.voter_id != p for v in s.vote_records)
        board = replace(
            s,
            vote_records=s.vote_records + [VoteRecord(p, t, d, 1) for d, t in self.ballots.items()],
        )
        board.vote_records.sort(key=lambda v: (v.day, v.round))
        ledger = PublicFactLedger(board)
        old = b.state.current_execution_target
        prior = b.links
        b.observe(ledger, solver, obs, board=board)
        assert b.link_context
        o, _, calls = b.link_context
        o = propagate(self.worlds, o, b.traits.stubbornness)
        self.worlds = {(x.wolves, x.fox, x.mad): x.weight for x in o.scenarios}

        # Same incoming commitment in both decisions. The ablation must
        # never write into tomorrow's state.
        def pick(inputs):
            b.state.current_execution_target = old
            b.links = prior
            b.link_context = (o, solver, inputs)
            b.recompute(ledger)
            target = b.state.current_execution_target
            assert target in s.votable_ids(p)
            return target

        alone = pick({}) if calls else None
        target = pick(calls)
        self.ballots[s.day] = target
        masses = Counter()
        for (w, _, _), weight in self.worlds.items():
            masses[w] += weight
        entry = dict(
            target=target,
            without_call=alone or target,
            wolves=masses.most_common(1)[0][0],
            worlds=json.dumps({"".join(map(str, k)): round(v, 6) for k, v in self.worlds.items()}),
            signals=",".join(sorted({z.kind for z in b.links.get(target, [])})),
        )
        self.trace.append(entry)
        return entry


def follow(n, detail, p):
    ids = {a: f"p{i}" for i, a in enumerate(sorted(map(clean, detail[2][1])))}
    players = {f"p{i}": PlayerState(f"p{i}", f"席{i}", R.VILLAGER) for i in range(17)}
    for name, pid in ids.items():
        players[pid].name = name
    s = GameState(n, players, phase=Phase.DISCUSSION, first_victim_id="p16")
    view = GenericVillagerPerspective(p)
    tracks = {k: Track(p, view, t) for k, t in TRAIT_PROFILES.items()}
    last = None
    rows = []
    prev = {}
    for d, (votes, roles, msgs) in sorted(detail.items()):
        truth = {ids[clean(a)]: r for a, r in roles.items()}
        if p not in truth:
            break
        s.day = d - 1
        for dead in sorted(set(s.alive_ids()) - truth.keys()):
            kill(s, dead, D.FIRST_VICTIM if dead == "p16" else D.ATTACKED, s.day - 1)
        declarations(s, [(a, t) for a, t in msgs if ids[a] != p], ids, last)
        chat = [
            ChatMessage(f"{d}-{i}", ids[a], t, ChatChannel.PUBLIC, s.day)
            for i, (a, t) in enumerate(msgs)
        ]
        s.chat_log.extend(m for m in chat if m.author_id != p)
        obs = ObservationSet.from_state(s)
        solver = build_solver(obs, view)
        decisions = {k: track.decide(s, solver, obs) for k, track in tracks.items()}
        # Human actions and truth are used for scoring only after all six decisions.
        rounds = [{ids[clean(a)]: ids[clean(t)] for a, t in v.items()} for v in votes]
        own = proposals(replace(s, chat_log=[m for m in chat if m.author_id == p]), "observer")
        stated = next(iter(own), "")
        calls = proposals(s, p)
        leaders = [q for q, w in calls.items() if w == max(calls.values()) and q != p]
        leader = leaders[0] if len(leaders) == 1 else ""
        decisions["human"] = dict(
            target=rounds[0][p], without_call="", wolves="", worlds="", signals=""
        )
        for k, v in decisions.items():
            old = prev.get(k, "")
            q = v["target"]
            rows.append(
                dict(
                    id=n,
                    day=d,
                    seat=p,
                    profile=k,
                    **v,
                    prev=old,
                    available=int(old in truth),
                    old_role=truth.get(old, ""),
                    role=truth[q],
                    human=rounds[0][p],
                    stated=stated,
                    call=leader,
                    actual_wolves=list(truth.values()).count("狼"),
                    size=len(truth),
                )
            )
            prev[k] = q
        for i, rd in enumerate(rounds, 1):
            s.vote_records.extend(VoteRecord(a, t, s.day, i) for a, t in rd.items() if a != p)
        last = Counter(rounds[-1].values()).most_common(1)[0][0]
        kill(s, last, D.EXECUTED, s.day)
    return rows


def run(row):
    n = row["id"]
    source = Path("private") / ("log" + n)
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    detail = {}
    extra = source.with_name("role" + n).read_bytes() if row.get("role_sha256") else None
    if extra is not None:
        assert hashlib.sha256(extra).hexdigest() == row["role_sha256"]
    parse(int(n), raw.decode(), detail, rolepage=extra.decode() if extra else None)
    ids = {a: f"p{i}" for i, a in enumerate(sorted(map(clean, detail[2][1])))}
    # Retrospective sampling only. No remaining lifetime enters follow().
    spans = Counter(
        ids[clean(a)] for _, roles, _ in detail.values() for a, r in roles.items() if r == "村"
    )
    p = min(spans, key=lambda a: (-spans[a], hashlib.sha256((n + a).encode()).digest()))
    rows = follow(n, detail, p)
    assert len(rows) == 7 * spans[p]
    print(n, len(rows) // 7, len(detail), flush=True)
    return rows


if __name__ == "__main__":
    games = read("archive.csv")
    assert len(games) == len({x["id"] for x in games}) == 100
    assert {x["id"] for x in games}.isdisjoint(x["id"] for x in read("training.csv"))
    with Pool(4) as pool:
        groups = pool.map(run, games, chunksize=1)
    save("history.csv", [r for g in groups for r in g])
