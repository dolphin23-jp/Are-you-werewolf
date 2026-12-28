import pytest

from app.ai.conversation import acceptable
from app.ai.reasoning.solver.backend import LabelledConstraint, RoleIs
from app.ai.reasoning.solver.z3_backend import Z3ConstraintBackend
from app.ai.table_read import attention, review, risks
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, VoteRecord
from tests.conftest import make_controller


def test_attention_uses_public_history_and_own_priorities():
    state = make_controller(seed=4).state
    state.day = 2
    state.vote_records.extend([VoteRecord("p2", "p3", 1, 1), VoteRecord("p2", "p4", 1, 2)])
    name = state.players["p1"].name
    for i, content in enumerate([name + "どう思う？", "ここ吊りたい", "狐ケアしよう"], 3):
        state.chat_log.append(ChatMessage(str(i), f"p{i}", content, ChatChannel.PUBLIC, 2))
    for persona, expected in zip(
        ["冷静な論客", "優しい世話役", "疑り深い探偵", "熱血な正義漢"],
        ["p2", "p3", "p4", "p5"],
        strict=True,
    ):
        assert attention(state, "p1", persona, None)[0][0] == expected
    before = review(state, "p1", "冷静な論客", "p6", None)
    state.chat_log.append(ChatMessage("secret", "p7", name + "指定、狐ケア", ChatChannel.WOLF, 2))
    state.players["p2"].role = RoleName.FOX
    assert review(state, "p1", "冷静な論客", "p6", None) == before
    assert state.players["p6"].name in before


def test_short_reply_echo_only_in_recent_public_context():
    state = make_controller(seed=4).state
    state.day = 2
    state.chat_log.append(ChatMessage("1", "p1", "根拠は？", ChatChannel.WOLF, 2))
    assert acceptable("もっと具体的に", state)
    state.chat_log.append(ChatMessage("2", "p1", "根拠は？", ChatChannel.PUBLIC, 2))
    assert not acceptable("もっと具体的に", state)
    assert acceptable("昨日の票替えの根拠は？", state)
    state.day = 3
    assert acceptable("もっと具体的に", state)


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        ("WFVVV", ["最後の狼吊りで狐勝ち"]),
        ("WVVVV", []),
        ("VWWVV", ["狼が半数以上で狼勝ち"]),
        ("VWWFV", ["狼が半数以上で狐勝ち"]),
        ("FWWVV", ["狼が半数以上で狼勝ち"]),
        ("VWWVVV", []),
    ],
)
def test_execution_outcomes(cards, expected):
    roles = {"W": RoleName.WEREWOLF, "F": RoleName.FOX, "V": RoleName.VILLAGER}
    ids = tuple(f"p{i}" for i in range(len(cards)))
    solver = Z3ConstraintBackend(
        ids,
        [
            LabelledConstraint(pid, RoleIs(pid, roles[c]), "known")
            for pid, c in zip(ids, cards, strict=True)
        ],
    )
    assert risks(ids, "p0", solver) == expected
