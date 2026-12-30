from app.ai.pressure_rates import WEIGHTS
from app.ai.reaction_context import Line, pressure_features, refined, scenes


def test_pressure_sources_and_expiry():
    history = [Line.make("甲", "乙が怪しい"), Line.make("丁", "乙を吊る？")]
    for e, mates, name in [("false_seer", (), "乙"), ("partner", ("乙",), "丙")]:

        def tags(lines, name=name, mates=mates):
            events = scenes(lines, name, not mates, False, mates, False, 10)
            return pressure_features(lines, name, mates, events, 10)

        assert e + ":single" in tags(history[:1])
        assert e + ":crowd" in tags(history)
        assert e + ":question" in tags(history)
        assert not tags(history + [Line.make(name, "待って")])
        base = (0.1, 0.2, 0.3, 0.4, 0.5, 0.01)
        row = refined(base, tags(history), WEIGHTS)
        assert abs(sum(row[:4]) - 1) < 1e-8
        assert abs(row[0] / row[2] - 1 / 3) < 1e-8
        assert row != base and refined(base, (), WEIGHTS) == base


def test_true_seer_and_unknown_pack():
    history = [Line.make("甲", "乙は偽だ")]
    assert not pressure_features(history, "乙", (), ("true_seer",), 10)
    assert not pressure_features(history, "丙", (), (), 10)
