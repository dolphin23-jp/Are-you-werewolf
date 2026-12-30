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
            kind = {"werewolf": "attack", "hunter": "guard", "seer": "divine"}[view["your_role"]]
            target = next(
                p["player_id"]
                for p in view["players"]
                if p["alive"]
                and p["player_id"] not in ["p0", view["first_victim_id"], *view["allies"]]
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
    generated = Browser(None, monkeypatch, "history").view()
    assert 0 <= generated["mock_seed"] <= 2147483647
    repeat = Browser(generated["mock_seed"], monkeypatch, "history").view()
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
