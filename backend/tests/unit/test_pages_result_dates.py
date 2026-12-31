"""Dates in the human player's public ability reports on GitHub Pages."""

import pytest

from app.pages.session import HUMAN, _Session


@pytest.fixture(params=["standard", "history"])
def discussion(request: pytest.FixtureRequest) -> _Session:
    game = _Session("あなた", 2, request.param)
    for route in ("start", "resolve-night", "start-discussion"):
        game.dispatch(route, {})
    # Date parsing only needs the current day, independent of actual night actions.
    game.game.state.day = 3
    return game


def test_each_target_gets_only_its_own_reported_night(discussion: _Session) -> None:
    message = discussion.dispatch(
        "chat",
        {
            "content": "占い師CO。初夜はアカリさんを占って白でした。"
            "昨夜、ハルト黒。１日目の夜：ユイ○。ソウタ●。"
        },
    )
    reports = discussion.dispatch("view", {})["public_result_claims"]
    assert {
        c["target_id"]: (c["referenced_day"], c["is_werewolf"], c["day"])
        for c in reports
        if c["claimant_id"] == HUMAN and c["source_message_id"] == message["message_id"]
    } == {"p1": (0, False, 3), "p2": (2, True, 3), "p3": (1, False, 3), "p4": (None, True, 3)}


@pytest.mark.parametrize(
    ("claim", "prefix", "expected"),
    [
        ("占い師", "占い結果：1日目の夜は", 1),
        ("占い師", "昨夜の占い結果は", 2),
        ("霊媒師", "昨夜の霊媒結果：", 2),
        ("霊媒師", "初夜は", None),
        ("占い師", "3日目の夜、", None),
        ("占い師", "昨日は", None),
        ("占い師", "今朝の", None),
        ("占い師", "初夜の話は後で。", None),
        ("占い師", "1日目の夜は誰を守った？ ", None),
    ],
)
def test_followup_after_co(
    discussion: _Session, claim: str, prefix: str, expected: int | None
) -> None:
    discussion.dispatch("chat", {"content": f"{claim}CO"})
    discussion.dispatch("chat", {"content": f"{prefix}アカリは黒です。"})
    reports = discussion.dispatch("view", {})["public_result_claims"]
    assert [c["referenced_day"] for c in reports if c["claimant_id"] == HUMAN] == [expected]
