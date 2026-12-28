from app.ai.conversation import ordinary_length, reply_rate, rhythm
from app.ai.pack import deal
from app.ai.personalities import PERSONALITIES
from app.ai.table_read import LENSES, ballot_read
from app.engine.state import VoteRecord
from tests.conftest import make_controller


def test_all_seats_keep_individual_lenses_and_lengths():
    assert {p.name for p in PERSONALITIES} == set(LENSES)
    assert len(set(LENSES.values())) == 17
    assert len({ordinary_length(2, 12, p) for p in PERSONALITIES}) == 3
    assert rhythm(1, 16).short > rhythm(3, 12).short
    assert rhythm(4, 6).pace > rhythm(4, 7).pace
    assert reply_rate(0.35, 0.20, "normal") > reply_rate(0.35, 0.55, "normal")
    assert reply_rate(0.35, 0.30, "terse") > reply_rate(0.35, 0.30, "wordy")


def test_initial_ballot_only():
    s = make_controller(seed=4).state
    s.day = 2
    s.vote_records.extend(VoteRecord(f"p{i}", "p8" if i <= 2 else "p9", 1, 1) for i in range(1, 5))
    s.vote_records.extend([VoteRecord("p2", "p9", 1, 2), VoteRecord("p3", "p8", 2, 1)])
    assert s.players["p2"].name in ballot_read(s, "p1")
    assert s.players["p3"].name not in ballot_read(s, "p1")
    s.vote_records[2] = VoteRecord("p3", "p8", 1, 1)
    assert "集中票" in ballot_read(s, "p1")


def test_all_four_pack_plans_are_reachable():
    plans = [deal(["p1", "p2", "p3"], seed) for seed in range(500)]
    assert {p.pattern_name for p in plans} == {"alpha", "beta", "gamma", "delta"}
    assert all(len(p.lurking_player_ids) + len(p.fake_role_by_player) == 3 for p in plans)
