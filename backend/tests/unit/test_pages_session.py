"""Drive the GitHub Pages bridge through the same URLs as the browser."""

import json
from typing import Any

import pytest

from app.pages import session


class Browser:
    def __init__(self, seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 100.0
        monkeypatch.setattr(session, "monotonic", lambda: self.now)
        info = json.loads(
            session.request_json(
                "/api/games",
                json.dumps(
                    {
                        "human_name": "テスト",
                        "seed": seed,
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
def test_complete_game(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    browser = Browser(seed, monkeypatch)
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
    assert log["final_state"] == browser.call("debug")
    assert log["final_state"]["winner"] or log["final_state"]["is_draw"]
