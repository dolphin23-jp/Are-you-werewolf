"""Drive the GitHub Pages bridge through the same URLs as the browser."""

import json
from typing import Any

import pytest

from app.pages import session


class Browser:
    def __init__(
        self, seed: int | None, monkeypatch: pytest.MonkeyPatch, mode: str = "standard"
    ) -> None:
        self.now = 100.0
        monkeypatch.setattr(session, "monotonic", lambda: self.now)
        info = json.loads(
            session.request_json(
                "/api/games",
                json.dumps(
                    {
                        "human_name": "テスト",
                        "seed": seed,
                        "mode": mode,
                    }
                ),
            )
        )
        assert len(info["player_names"]) == 17
        assert info["human_player_id"] == "p0"
        self.url = f"/api/games/{info['session_id']}/"
        self.call("start")

    def call(self, route: str, **body: Any) -> dict[str, Any]:
        data = json.loads(session.request_json(self.url + route, json.dumps(body)))
        assert isinstance(data, dict)
        return data

    def view(self, elapsed: float = 0) -> dict[str, Any]:
        self.now += elapsed
        return self.call("view?player_id=p0")


def test_public_chat_and_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = Browser(2, monkeypatch)
    browser.call("resolve-night")
    browser.call("start-discussion")
    first = browser.view()
    assert len(first["public_chat"]) == 1
    assert first["private_chat"] == []
    assert all("role" not in p for p in first["players"])
    with pytest.raises(ValueError):
        browser.call("chat", content="秘密", channel="wolf")
    with pytest.raises(ValueError):
        browser.call("transcript")

    browser.call("discussion-control", action="pause")
    assert browser.view(60)["public_chat"] == first["public_chat"]
    browser.call("discussion-control", action="step")
    stepped = browser.view(60)
    assert stepped["discussion_paused"]
    assert len(stepped["public_chat"]) == 2
    browser.call("discussion-control", action="resume")
    for _ in range(24):
        current = browser.view(3)
        if current["awaiting_your_speech"]:
            break
    assert current["speech_wait_token"]
    browser.call("pass-turn")
    assert not browser.view()["awaiting_your_speech"]
    reply = browser.call(
        "chat", content="占い師CO。アカリは白です。", reply_to=first["public_chat"][0]["message_id"]
    )
    view = browser.view()
    assert view["public_chat"][-1]["reply_to"] == first["public_chat"][0]["message_id"]
    assert any(
        c["source_message_id"] == reply["message_id"] and c["claimed_role"] == "seer"
        for c in view["co_declarations"]
    )
    assert any(
        c["target_id"] == "p1" and c["claimant_id"] == "p0" and not c["is_werewolf"]
        for c in view["public_result_claims"]
    )
    browser.call("chat", content="CO撤回")
    assert all(c["player_id"] != "p0" for c in browser.view()["co_declarations"])


@pytest.mark.parametrize(("seed", "channel"), [(3, "wolf"), (1, "freemason")])
def test_team_chat(monkeypatch: pytest.MonkeyPatch, seed: int, channel: str) -> None:
    browser = Browser(seed, monkeypatch)
    mid = browser.call("chat", channel=channel, content="占い師CO")["message_id"]
    view = browser.view()
    assert view["private_chat"][-1]["message_id"] == mid
    assert view["public_chat"] == []
    assert view["co_declarations"] == []


def test_can_skip_first_divination(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = Browser(4, monkeypatch)
    assert browser.view()["phase"] == "night"
    browser.call("resolve-night")
    assert browser.view()["phase"] == "dawn"
    assert not browser.view()["your_divine_results"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 11, 12, 13, 16, 17])
@pytest.mark.parametrize("mode", ["standard", "history"])
def test_complete_game(monkeypatch: pytest.MonkeyPatch, seed: int, mode: str) -> None:
    browser = Browser(seed, monkeypatch, mode)
    assert "mock_decisions" not in browser.call("debug")
    assert "mock_decisions" not in browser.view()
    with pytest.raises(ValueError):
        browser.call("transcript")
    assert browser.view()["players"][0]["alive"]
    for _ in range(350):
        view = browser.view(35)
        phase = view["phase"]
        if phase == "game_over":
            break
        if not view["players"][0]["alive"]:
            continue  # No further actions from the spectator.
        if phase == "dawn":
            browser.call("start-discussion")
        elif phase == "discussion":
            if view["discussion_progress"]["spoken"] >= 3:
                browser.call("end-discussion")
        elif phase in ("voting", "runoff"):
            candidates = view["runoff_candidates"] or [
                p["player_id"] for p in view["players"] if p["alive"]
            ]
            browser.call("vote", target_id=next(pid for pid in candidates if pid != "p0"))
        elif phase == "vote_result":
            browser.call("start-night")
        elif phase == "night":
            if view["your_role"] == "seer":
                kind = "divine"
            elif view["day"] > 0 and view["your_role"] == "hunter":
                kind = "guard"
            elif view["day"] > 0 and view.get("is_alpha_wolf"):
                kind = "attack"
            else:
                browser.call("resolve-night")
                continue
            target = next(
                p["player_id"]
                for p in view["players"]
                if p["alive"]
                and p["player_id"] not in ["p0", view.get("first_victim_id"), *view["allies"]]
            )
            browser.call("night-action", target_id=target, action_type=kind)
    assert view["phase"] == "game_over"
    assert view["vote_history"]
    log = browser.call("transcript")
    debug = browser.call("debug")
    if mode == "history":
        assert view["mock_seed"] == seed
        assert log["seed"] == seed and log["provider"] == "browser-history"
        assert log["mock_decisions"] and debug.pop("mock_decisions") == log["mock_decisions"]
        assert all(item["actor"] != "p0" for item in log["mock_decisions"])
        messages = {m["message_id"] for m in view["public_chat"]}
        assert log["mock_sources"]
        assert all(item["message_id"] in messages for item in log["mock_sources"])
    else:
        assert log["provider"] == "browser"
        assert "mock_mode" not in view and "mock_seed" not in view
        assert "mock_decisions" not in log and "mock_sources" not in log
    assert log["final_state"] == debug
    assert log["final_state"]["winner"] or log["final_state"]["is_draw"]


def test_history_questions_and_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    def round_one() -> list[dict[str, Any]]:
        browser = Browser(2, monkeypatch, "history")
        assert browser.view()["mock_mode"] == "history"
        browser.call("resolve-night")
        browser.call("start-discussion")
        question = browser.call("chat", content="ハルト、誰を疑ってる？")
        first = browser.view(3)["public_chat"][-1]
        assert first["author_id"] == "p2" and first["reply_to"] == question["message_id"]
        # A question about a previous message can reach an AI after its last turn.
        for _ in range(24):
            browser.view(35)
        follow_up = browser.call("chat", content="どうして？", reply_to=first["message_id"])
        lines = browser.view(3)["public_chat"]
        assert isinstance(lines, list)
        assert lines[-1]["author_id"] == "p2" and lines[-1]["reply_to"] == follow_up["message_id"]
        return lines

    assert round_one() == round_one()
    opening = Browser(None, monkeypatch, "history")
    opening.call("resolve-night")
    generated = opening.view()
    assert 0 <= generated["mock_seed"] <= 2147483647
    replay = Browser(generated["mock_seed"], monkeypatch, "history")
    replay.call("resolve-night")
    repeat = replay.view()
    assert generated["your_role"] == repeat["your_role"]
    assert generated["first_victim_id"] == repeat["first_victim_id"]


@pytest.mark.parametrize("seed", [-1, 2147483648, True, 3.5, "1"])
def test_history_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="シード値"):
        session.request_json("/api/games", json.dumps({"mode": "history", "seed": seed}))


def test_proposal_changes_ballot_and_retraction_restores_control() -> None:
    def ballots(*messages: str) -> dict[str, str]:
        game = session._Session("あなた", 2, "history")
        game.dispatch("start", {})
        game.dispatch("resolve-night", {})
        game.dispatch("start-discussion", {})
        game.dispatch("chat", {"content": "ハルト、誰を疑ってる？"})
        game.dispatch("discussion-control", {"action": "step"})
        for message in messages:
            game.dispatch("chat", {"content": message})
        game.dispatch("end-discussion", {})
        game.dispatch("vote", {"target_id": "p1"})
        return {r.voter_id: r.target_id for r in game.game.state.vote_records if r.voter_id != "p0"}

    control = ballots()
    proposed = ballots("指定：ソウタ")
    assert list(proposed.values()).count("p4") > list(control.values()).count("p4")
    assert ballots("指定：ソウタ", "指定撤回") == control


def _first_regular_night(browser: Browser) -> dict[str, Any]:
    browser.call("resolve-night")
    browser.call("start-discussion")
    browser.call("end-discussion")
    view = browser.view()
    while view["phase"] in ("voting", "runoff"):
        choices = view["runoff_candidates"] or [
            p["player_id"] for p in view["players"] if p["alive"]
        ]
        browser.call("vote", target_id=next(pid for pid in choices if pid != "p0"))
        view = browser.view()
    assert view["phase"] == "vote_result" and view["players"][0]["alive"]
    browser.call("start-night")
    night = browser.view(3600)
    assert night["phase"] == "night" and night["last_resolved_night"] == 0
    return night


@pytest.mark.parametrize("mode", ["standard", "history"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 11, 13, 16, 17])
def test_every_living_seat_gets_an_opening_night(
    monkeypatch: pytest.MonkeyPatch, mode: str, seed: int
) -> None:
    browser = Browser(seed, monkeypatch, mode)
    initial = browser.view()
    assert initial["phase"] == "night"
    assert initial["day"] == 0 and initial["last_resolved_night"] is None
    assert initial["your_pack_attacks"] == initial["your_divine_results"] == []
    assert all(player["alive"] for player in initial["players"])
    if initial["your_role"] != "seer":
        assert initial["first_victim_id"] is None
    with pytest.raises(ValueError):
        browser.call("start-discussion")
    if initial["your_role"] == "werewolf":
        browser.call("chat", content="襲撃先：ソウタ", channel="wolf")
        assert "初夜" in browser.view()["private_chat"][-1]["content"]
        assert not browser.view()["your_pack_candidates"]
    if initial["your_role"] == "freemason":
        browser.call("chat", content="明日は一緒にCOしよう。", channel="freemason")
        assert (
            browser.view()["private_chat"][-1]["reply_to"]
            == browser.view()["private_chat"][-2]["message_id"]
        )
    assert browser.view(3600)["phase"] == "night"
    browser.call("resolve-night")
    morning = browser.view()
    assert morning["phase"] == "dawn" and morning["last_resolved_night"] == 0
    assert not morning["your_pack_attacks"] and not morning["your_pack_candidates"]
    assert morning["public_chat"] == []
    with pytest.raises(ValueError):
        browser.call("resolve-night")


@pytest.mark.parametrize("mode", ["standard", "history"])
@pytest.mark.parametrize(
    ("seed", "action", "record"),
    [
        (5, "divine", "your_divine_results"),
        (16, "guard", "your_guard_records"),
        (11, "attack", "your_pack_attacks"),
    ],
)
def test_required_actions_cannot_be_skipped(
    monkeypatch: pytest.MonkeyPatch, mode: str, seed: int, action: str, record: str
) -> None:
    browser = Browser(seed, monkeypatch, mode)
    night = _first_regular_night(browser)
    assert not night[record]
    with pytest.raises(ValueError, match="選んでください"):
        browser.call("resolve-night")
    assert browser.view()["phase"] == "night"
    if action == "attack":
        assert night["is_alpha_wolf"] and night["your_pack_candidates"]
        with pytest.raises(ValueError):
            browser.call("night-action", action_type="attack", target_id=night["allies"][0])
    browser.call("night-action", action_type=action, target_id="p4")
    view = browser.view()
    assert view["phase"] == "dawn"
    assert view[record][0]["day"] == 1 and view[record][0]["target_id"] == "p4"
    assert "succeeded" not in view[record][0]


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_wolf_consultation_precedes_the_ai_alpha_choice(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    browser = Browser(3, monkeypatch, mode)
    night = _first_regular_night(browser)
    assert not night["is_alpha_wolf"]
    assert night["alpha_wolf_id"] in night["allies"]
    assert {c["wolf_id"] for c in night["your_pack_candidates"]} == set(night["allies"])
    assert all(c["target_id"] != "p8" for c in night["your_pack_candidates"])
    with pytest.raises(ValueError):
        browser.call("night-action", action_type="attack", target_id="p8")
    for suggestion in ["襲撃先：ソウタ", "襲撃先を撤回します。", "襲撃先：カイト"]:
        browser.call("chat", channel="wolf", content=suggestion)
    pending = browser.view(3600)
    assert pending["phase"] == "night" and pending["your_pack_attacks"] == []
    assert pending["public_chat"] == night["public_chat"]
    proposals = pending["your_pack_candidates"]
    assert [c["target_id"] for c in proposals if c["wolf_id"] == "p0"] == ["p8"]
    browser.call("resolve-night")
    view = browser.view()
    assert view["your_pack_attacks"] == [
        {"day": 1, "wolf_id": night["alpha_wolf_id"], "target_id": "p8"}
    ]
    assert view["your_pack_candidates"] == proposals


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_medium_waits_for_dawn_then_keeps_private_result(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    browser = Browser(19, monkeypatch, mode)
    night = _first_regular_night(browser)
    assert not night["your_medium_results"]
    dead = next(p for p in night["players"] if p["death_cause"] == "executed")
    browser.call("resolve-night")
    result = browser.view()["your_medium_results"]
    assert result[0]["target_id"] == dead["player_id"] and result[0]["day"] == 1
    browser.call("start-discussion")
    current = browser.view()
    assert current["your_medium_results"] == result
    assert not current["your_pack_attacks"] and not current["your_pack_candidates"]


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_withdrawn_night_proposal_restores_the_original_alpha_plan(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    browser = Browser(3, monkeypatch, mode)
    night = _first_regular_night(browser)
    initial = next(
        c for c in night["your_pack_candidates"] if c["wolf_id"] == night["alpha_wolf_id"]
    )
    browser.call("chat", channel="wolf", content="襲撃先：カイト")
    browser.call("chat", channel="wolf", content="襲撃先を撤回します。")
    assert browser.view()["your_pack_candidates"] == night["your_pack_candidates"]
    browser.call("resolve-night")
    assert browser.view()["your_pack_attacks"] == [initial]


def test_freeze_reply_window(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = Browser(2, monkeypatch, "history")
    browser.call("resolve-night")
    browser.call("start-discussion")
    for _ in range(32):
        if browser.view(4)["awaiting_your_speech"]:
            break
    before = browser.view(1)
    assert before["awaiting_your_speech"]
    browser.call("discussion-control", action="pause")
    browser.view(120)
    browser.call("discussion-control", action="pause")
    browser.call("pass-turn")
    browser.call("discussion-control", action="resume")
    after = browser.view()
    assert before["speech_wait_remaining_seconds"] == after["speech_wait_remaining_seconds"]
    assert before["speech_wait_token"] == after["speech_wait_token"]
    assert before["public_chat"] == after["public_chat"]
