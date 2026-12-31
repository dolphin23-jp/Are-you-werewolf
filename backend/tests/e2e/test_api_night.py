"""Living human seats own the night clock, even without a target picker."""

import asyncio

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.config as config
from app.api import routes_game
from app.api.schemas import ChatRequest, NightActionRequest
from app.config import Settings
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.main import create_app
from app.sessions.models import GameSession
from app.sessions.store import get_session_store


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        config,
        "_settings",
        Settings(werewolf_llm_provider="mock", werewolf_reasoning_engine="legacy"),
    )
    return TestClient(create_app())


def game(client: TestClient, seed: int) -> tuple[str, GameSession]:
    body = client.post("/api/games", json={"seed": seed}).json()
    session = get_session_store().get(body["session_id"])
    assert session is not None
    return f"/api/games/{session.session_id}", session


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 11, 12, 13, 16, 17, 50])
def test_every_role_starts_on_a_playable_first_night(client: TestClient, seed: int) -> None:
    url, session = game(client, seed)
    assert client.post(url + "/start").status_code == 200
    state = session.controller.state
    assert state.first_victim_id not in {None, session.human_id}
    view = client.get(url + "/view").json()
    assert view["phase"] == "night" and view["day"] == 0
    assert view["last_resolved_night"] is None
    assert view["night_resolving"] is False
    if view["your_role"] == "seer":
        assert view["first_victim_id"] == state.first_victim_id
    else:
        assert view["first_victim_id"] is None
    assert not state.divine_records and not state.death_records
    if view["your_role"] == "seer" and seed == 4:
        target = next(pid for pid in state.alive_ids() if pid not in {"p0", state.first_victim_id})
        choice = {"action_type": "divine", "target_id": target}
        assert client.post(url + "/night-action", json=choice).status_code == 200
        result = client.get(url + "/view").json()["your_divine_results"]
        assert len(result) == 1 and result[0]["target_id"] == target
    else:
        assert client.post(url + "/resolve-night").status_code == 200
        if view["your_role"] == "seer":
            assert not state.divine_records  # explicit skip on the first night
        else:
            assert len(state.divine_records) == 1  # human confirmation ran the AI
    assert state.phase == Phase.DAWN and state.last_resolved_night == 0
    assert client.post(url + "/resolve-night").status_code == 400


@pytest.mark.parametrize(
    ("seed", "kind", "records"),
    [
        (4, "divine", "your_divine_results"),
        (16, "guard", "your_guard_records"),
        (11, "attack", "your_pack_attacks"),
    ],
)
def test_required_choices_cannot_be_skipped(
    client: TestClient, seed: int, kind: str, records: str
) -> None:
    url, session = game(client, seed)
    state = session.controller.state
    state.phase, state.day = Phase.VOTE_RESULT, 1
    assert client.post(url + "/start-night").status_code == 200
    assert state.phase == Phase.NIGHT
    assert client.post(url + "/resolve-night").status_code == 400
    assert state.last_resolved_night is None
    target = next(
        p.player_id
        for p in state.players.values()
        if p.player_id != session.human_id and p.role == RoleName.VILLAGER
    )
    choice = {"action_type": kind, "target_id": target}
    assert client.post(url + "/night-action", json=choice).status_code == 200
    assert client.get(url + "/view").json()[records][0]["target_id"] == target
    assert state.phase == Phase.DAWN
    assert client.post(url + "/night-action", json=choice).status_code == 400


@pytest.mark.parametrize(("seed", "channel"), [(1, "freemason"), (3, "wolf")])
def test_private_chat_on_night_zero(client: TestClient, seed: int, channel: str) -> None:
    url, session = game(client, seed)
    with client:
        assert client.post(url + "/start").status_code == 200
        assert client.post(url + "/chat", json={"content": "明日はどうする？"}).status_code == 400
        req = {"channel": channel, "content": "明日はどうする？"}
        assert client.post(url + "/chat", json=req).status_code == 200
        view = client.get(url + "/view").json()
        assert view["phase"] == "night"
        assert view["private_chat"][0]["content"] == req["content"]
        assert not view["public_chat"]
        assert client.post(url + "/resolve-night").status_code == 200
        messages = client.get(url + "/view").json()["private_chat"]
        assert any(m["author_id"] != session.human_id and m["phase"] == "night" for m in messages)


def test_non_alpha_confers_and_sees_the_attack_only_after_resolution(client: TestClient) -> None:
    url, session = game(client, 3)
    state = session.controller.state
    state.phase, state.day = Phase.VOTE_RESULT, 1
    target = next(p for p in state.players.values() if p.role == RoleName.VILLAGER)
    with client:
        assert client.post(url + "/start-night").status_code == 200
        choice = {"action_type": "attack", "target_id": target.player_id}
        assert client.post(url + "/night-action", json=choice).status_code == 400
        req = {"channel": "wolf", "content": "襲撃先：" + target.name}
        assert client.post(url + "/chat", json=req).status_code == 200
        view = client.get(url + "/view").json()
        assert view["phase"] == "night" and not view["is_alpha_wolf"]
        assert view["alpha_wolf_id"] == session.controller.alpha_wolf_id
        assert view["your_pack_attacks"] == []
        assert {"day": 1, "wolf_id": "p0", "target_id": target.player_id} in view[
            "your_pack_candidates"
        ]
        assert client.post(url + "/resolve-night").status_code == 200
        view = client.get(url + "/view").json()
        assert view["phase"] == "dawn" and len(view["your_pack_attacks"]) == 1
        assert view["your_pack_attacks"][0] == {
            "day": 1,
            "wolf_id": session.controller.alpha_wolf_id,
            "target_id": state.attack_records[0].target_id,
        }
        outsider = client.get(url + "/view", params={"player_id": target.player_id}).json()
        assert not outsider["your_pack_attacks"] and not outsider["your_pack_candidates"]
        assert "alpha_wolf_id" not in outsider


@pytest.mark.parametrize("dead", [False, True])
async def test_resolution_runs_once_even_for_an_observer_or_a_second_tab(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, dead: bool
) -> None:
    url, session = game(client, 11)
    sid = session.session_id
    state = session.controller.state
    state.phase, state.day = Phase.VOTE_RESULT, 1
    if dead:
        state.players[session.human_id].alive = False
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def hold_night(_: GameSession) -> None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        state.phase = Phase.DAWN

    monkeypatch.setattr(session.coordinator, "run_night_phase", hold_night)
    target = next(p.player_id for p in state.players.values() if p.role == RoleName.VILLAGER)
    req = NightActionRequest(action_type="attack", target_id=target)
    if dead:
        first = asyncio.create_task(routes_game.start_night(sid))
    else:
        await routes_game.start_night(sid)
        first = asyncio.create_task(routes_game.night_action(sid, req, None))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert client.get(url + "/view").json()["night_resolving"] is True
        for duplicate in (
            routes_game.resolve_night(sid),
            routes_game.night_action(sid, req, None),
            routes_game.chat(sid, ChatRequest(content="まだ？", channel="wolf"), None),
        ):
            with pytest.raises(HTTPException) as error:
                await duplicate
            assert error.value.status_code == 409
    finally:
        release.set()
        await first
    assert calls == 1 and not session.night_resolving
    assert client.post(url + "/resolve-night").status_code == 400


def test_unresolved_night_can_be_retried(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, session = game(client, 2)
    assert client.post(url + "/start").status_code == 200

    async def incomplete(_: GameSession) -> None:
        pass

    with monkeypatch.context() as stub:
        stub.setattr(session.coordinator, "run_night_phase", incomplete)
        assert client.post(url + "/resolve-night").status_code == 409
    assert client.get(url + "/view").json()["night_resolving"] is False
    assert client.post(url + "/resolve-night").status_code == 200
    assert session.controller.state.phase == Phase.DAWN
