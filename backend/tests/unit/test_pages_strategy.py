"""Regressions for browser-only history opponents. No provider calls."""

import pytest

from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName as Role
from app.engine.state import ChatMessage, DivineRecord, VoteRecord
from app.pages.history_bots import HistoryBots


def table(role: Role = Role.VILLAGER) -> HistoryBots:
    specs = [PlayerSpec(f"p{i}", f"村人{i}", i == 0) for i in range(17)]
    game = GameController("local", specs, seed=7, forced_roles={"p1": role})
    game.state.day = game.state.vote_round = 1
    game.state.phase = Phase.DISCUSSION
    return HistoryBots(game, 17)


def announce(bots: HistoryBots, monkeypatch: pytest.MonkeyPatch) -> str:
    def explicit(pid: str, target: str, reply: ChatMessage | None) -> str:
        assert bots.book
        return bots.book.pick(bots, "vote", target)

    monkeypatch.setattr(bots, "_custom_line", explicit)
    bots.speak("p1")
    return bots.declared_votes["p1"]


def test_public_vote_survives_pressure_and_resets_next_day(monkeypatch: pytest.MonkeyPatch) -> None:
    bots = table()
    old = announce(bots, monkeypatch)
    assert bots._calls("p2")["p1"] == (old, 1)
    assert "p1" not in bots._calls("p1")
    new = next(p for p in ("p2", "p3") if p != old)
    for speaker in ("p4", "p5", "p6"):
        bots.game.chat(speaker, f"{bots._name(new)}を吊ろう")
    bots.game.co("p7" if old != "p7" else "p8", Role.MEDIUM)
    bots.state.phase = Phase.VOTING
    assert bots._suspect("p1", [new, old]) == old
    assert "宣言を維持" in str(bots.decisions[-1]["reason"])
    bots.discussion()
    assert not bots.declared_votes


def test_new_information_and_runoff_explain_ballot_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    bots = table()
    old = announce(bots, monkeypatch)
    new, alt, partner = [p for p in ("p2", "p3", "p4", "p5") if p != old][:3]
    confirm(bots, old, partner)
    bots.state.phase = Phase.VOTING
    assert bots._suspect("p1", [old, new]) == new
    reason = str(bots.decisions[-1]["reason"])
    assert f"{bots._name(old)}→{bots._name(new)}" in reason and "共有" in reason
    bots.state.vote_records.append(VoteRecord("p1", new, 1, 1))
    bots.state.phase = Phase.RUNOFF
    bots.state.vote_round = 2
    bots.state.runoff_candidates = ["p1", alt]
    assert bots._suspect("p1", bots.state.votable_ids("p1")) == alt
    reason = str(bots.decisions[-1]["reason"])
    assert f"{bots._name(new)}→{bots._name(alt)}" in reason and "対象外" in reason


def test_questions_are_not_votes(monkeypatch: pytest.MonkeyPatch) -> None:
    bots = table()
    monkeypatch.setattr(bots, "_custom_line", lambda *_: "今日は誰を吊る？")
    bots.speak("p1")
    assert bots.plans and not bots.declared_votes


def confirm(bots: HistoryBots, a: str, b: str) -> None:
    for actor, other in ((a, b), (b, a)):
        bots.game.co(actor, Role.FREEMASON)
        bots.game.claim_freemason_partner(actor, other)


@pytest.mark.parametrize("role", [Role.VILLAGER, Role.FOX, Role.WEREWOLF, Role.MADMAN])
def test_confirmed_pair_is_not_the_default_ballot(role: Role) -> None:
    bots = table(role)
    a, b, other = [p for p in bots.state.votable_ids("p1") if p not in bots._allies("p1")][:3]
    confirm(bots, a, b)
    bots.game.public_result("p9", "seer", a, True)
    assert bots._suspect("p1", [a, b, other]) == other


def test_pair_protection_requires_both_claims_to_still_be_active() -> None:
    bots = table()
    confirm(bots, "p2", "p3")
    assert bots._assessment("p1")[0].claim_trust["p2"] == 1
    bots.game.retract_co("p3")
    trust = bots._assessment("p1")[0].claim_trust
    assert trust["p2"] < 1 and "p3" not in trust


def test_private_seer_black_overrides_pair_claim() -> None:
    bots = table(Role.SEER)
    confirm(bots, "p2", "p3")
    bots.state.divine_records.append(DivineRecord("p1", "p2", 0, True))
    assert bots._suspect("p1", ["p2", "p4"]) == "p2"


def test_independent_evidence_and_discredited_sources() -> None:
    bots = table()
    bots.game.public_result("p2", "seer", "p4", True)
    initial = bots._assessment("p1")[0].public_suspicion["p4"]
    bots.game.chat("p2", "村人4を吊ろう")
    assert bots._assessment("p1")[0].public_suspicion["p4"] == initial
    bots.game.public_result("p3", "seer", "p4", True)
    assert bots._assessment("p1")[0].public_suspicion["p4"] > initial
    bots.game.public_result("p2", "seer", "p1", True)
    assert bots._assessment("p1")[0].public_suspicion["p4"] == initial


def test_only_one_wolf_distances_after_a_report_and_independent_pressure() -> None:
    bots = table(Role.WEREWOLF)
    wolves = bots._allies("p1")
    town = [p for p in bots.state.votable_ids("p1") if p not in wolves]
    bots.game.public_result(town[0], "seer", "p1", True)
    bots.game.chat(town[1], "村人1を吊ろう")
    assert all(bots._suspect(p, ["p1", town[3]]) == town[3] for p in wolves)
    bots.game.chat(town[2], "村人1を吊ろう")
    bots.state.phase = Phase.VOTING
    choices = [bots._suspect(p, ["p1", town[3]]) for p in wolves]
    assert choices.count("p1") == 1
    assert "身内票" in str(bots.decisions[choices.index("p1")]["reason"])
    for pid in town[4:]:
        bots.state.players[pid].alive = False
    assert all(bots._suspect(p, ["p1", town[3]]) == town[3] for p in wolves)


def test_pack_suggestion_only_applies_to_an_eligible_night_attack() -> None:
    bots = table(Role.WEREWOLF)
    candidates = [p for p in bots.state.votable_ids("p1") if p not in bots._allies("p1")][:2]
    original = bots._suspect("p1", candidates)
    bots.pack_target = next(p for p in candidates if p != original)
    assert bots._suspect("p1", candidates) == original
    bots.state.phase = Phase.NIGHT
    assert bots._night_target("p1", "attack", candidates, {}) == bots.pack_target
    assert "提案を採用" in str(bots.decisions[-1]["reason"])
    bots.pack_target = bots._allies("p1")[0]
    assert bots._night_target("p1", "attack", candidates, {}) in candidates
    assert "提案を採用" not in str(bots.decisions[-1]["reason"])


def test_only_a_second_mutual_pair_contests_the_first_pair() -> None:
    bots = table()
    confirm(bots, "p2", "p3")
    bots.game.co("p4", Role.FREEMASON)
    bots.game.claim_freemason_partner("p4", "p5")
    assert bots._assessment("p1")[0].claim_trust["p2"] == 1
    bots.game.co("p5", Role.FREEMASON)
    bots.game.claim_freemason_partner("p5", "p4")
    trust = bots._assessment("p1")[0].claim_trust
    assert all(trust[p] < 1 for p in ("p2", "p3", "p4", "p5"))
    bots.state.phase = Phase.VOTING
    bots._suspect("p1", ["p2", "p4"])
    assert "対抗共有あり" in str(bots.decisions[-1]["opposition"])
    bots.game.retract_co("p5")
    assert bots._assessment("p1")[0].claim_trust["p2"] == 1


def test_wolf_recognizes_risk_of_targeting_shared_on_successive_days() -> None:
    bots = table(Role.WEREWOLF)
    a, b = [p for p in bots.state.votable_ids("p1") if p not in bots._allies("p1")][:2]
    confirm(bots, a, b)
    bots.state.vote_records.append(VoteRecord("p1", a, 1, 1))
    bots.state.phase = Phase.RUNOFF
    bots._suspect("p1", [b])
    assert "繰り返し" not in str(bots.decisions[-1]["opposition"])
    bots.state.day = 2
    bots.state.phase = Phase.VOTING
    bots._suspect("p1", [b])
    assert "繰り返し" in str(bots.decisions[-1]["opposition"])


def test_ballot_review_separates_pressure_from_reports_and_opposing_evidence() -> None:
    bots = table(Role.HUNTER)
    bots.game.public_result("p2", "seer", "p3", True)
    bots.game.chat("p2", "村人3を吊ろう")
    bots.game.public_result("p4", "seer", "p3", False)
    bots.game.chat("p5", "村人3を吊ろう")
    bots.state.phase = Phase.VOTING
    bots._suspect("p1", ["p3"])
    decision = bots.decisions[-1]
    assert "村人2の黒判定" in str(decision["support"])
    assert "村人2の吊り提案" not in str(decision["support"])
    assert "村人5の吊り提案（追随材料）" in str(decision["support"])
    assert decision["opposition"] == "村人4の白判定"
    assert "村人3に投票" in str(decision["judgment"])
    assert decision["reason"]
    assert "mock_decisions" not in bots.game.get_player_view("p0")
    bots.state.phase = Phase.NIGHT
    bots._night_target("p1", "guard", ["p3"], {})
    assert not {"support", "opposition", "judgment"}.intersection(bots.decisions[-1])
