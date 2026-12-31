"""Private, advisory wolf chat in the browser simulation."""

from __future__ import annotations

import random

from app.ai.reasoning.belief.utility import attack_utility
from app.engine.pack import pack_intent
from app.engine.phases import Phase
from app.engine.roles import ROLE_DEFINITIONS, RoleName
from app.engine.state import ChatMessage
from app.pages.bots import Bots
from app.pages.history_bots import HistoryBots


def _preferences(bots: Bots, advisor: str) -> dict[str, float]:
    """A suggestion uses public information and the wolf's own knowledge only."""
    options = [p.player_id for p in bots.state.alive_players() if p.role != RoleName.WEREWOLF]
    if isinstance(bots, HistoryBots):
        inputs, _ = bots._assessment(advisor)
        return {p: attack_utility(inputs, p) - bots.retry_cost(p) for p in options}
    claimed = {c.player_id for c in bots.state.co_declarations}
    return {p: float(p in claimed) for p in options}


def suggest_attacks(bots: Bots, human: str) -> None:
    """Give the human real proposals to compare before the alpha commits."""
    state = bots.state
    for wolf in state.players_by_role(RoleName.WEREWOLF):
        advisor = wolf.player_id
        if not wolf.alive or advisor == human:
            continue
        scores = _preferences(bots, advisor)
        scores = {p: s for p, s in scores.items() if p not in bots.team.avoid} or scores
        # A preview must neither consume decision RNG nor log an actual attack.
        if isinstance(bots, HistoryBots):
            rng = bots._decision_rng(advisor, "attack")
            target = max(scores, key=lambda p: scores[p] + rng.uniform(-1.1, 1.1))
        else:
            rng = random.Random(f"{state.day}:{advisor}")
            target = max(scores, key=lambda p: scores[p] + rng.random())
        name = state.players[target].name
        if advisor == bots.game.alpha_wolf_id:
            text = f"今夜の襲撃候補は{name}。ほかに狙いたい相手はいる？"
        elif bots.pack_target == target:
            text = f"私も{name}を襲いたい。"
        else:
            text = f"{name}を噛むのはどうかな。"
        bots.game.chat(advisor, text, "wolf")


def consult_pack(bots: Bots, message: ChatMessage) -> None:
    state = bots.state
    wolves = [p.player_id for p in state.players_by_role(RoleName.WEREWOLF) if p.alive]
    mates = [p for p in wolves if p != message.author_id]
    if not mates:
        return
    alpha = bots.game.alpha_wolf_id
    advisor = alpha if alpha in mates else mates[0]

    def answer(text: str) -> None:
        bots.team.note(state.day + int(state.phase == Phase.DAWN), text)
        bots.game.chat(
            advisor, text, "wolf", reply_to=message.message_id, quote=message.content[:100]
        )

    intent, target = pack_intent(state, message)
    if intent == "other":
        return
    if state.phase == Phase.NIGHT and state.day == 0:
        answer("初夜は襲撃できないよ。明日の動き方を相談しよう。")
        return

    # The engine already accepted, changed or withdrew the human's proposal.
    # Read it back so the chat, private ledger and AI use the same choice.
    day = state.day + (state.phase == Phase.DAWN)
    bots.pack_target = state.pack_candidates.get((day, message.author_id))
    if intent == "retract":
        bots.team.avoid.clear()
        answer("了解、いったん白紙に戻そう。")
        return
    if intent == "avoid":
        if target and target in _preferences(bots, advisor):
            bots.team.avoid.add(target)
            name = state.players[target].name
            answer(f"{name}は回避しよう。ほかに襲える人がいればそちらを優先するよ。")
        else:
            answer("誰を避けたい？「名前を噛まないで」と教えて。")
        return

    if target:
        bots.team.avoid.discard(target)
    scores = {p: s for p, s in _preferences(bots, advisor).items() if p not in bots.team.avoid}
    if not scores:
        return
    alternative = max(scores, key=scores.__getitem__)
    if isinstance(bots, HistoryBots) and state.phase == Phase.NIGHT:
        rng = bots._decision_rng(advisor, "attack")
        alternative = max(
            scores, key=lambda p: scores[p] + (3 if p == target else 0) + rng.uniform(-1.1, 1.1)
        )
    other = state.players[alternative].name
    if not target:
        answer(f"私の襲撃候補は{other}。候補があれば「襲撃先：名前」で教えて。")
    elif target not in scores:
        answer("その相手は襲えないよ。生存中の仲間以外から選ぼう。")
    else:
        name = state.players[target].name
        if alternative != target and (
            state.phase == Phase.NIGHT or scores[alternative] - scores[target] > 1.5
        ):
            claims = {c.player_id: c.claimed_role for c in state.co_declarations}
            claim = claims.get(alternative)
            if claim:
                reason = f"{ROLE_DEFINITIONS[claim].label_ja}COの{other}を襲いたい。"
            elif any(r.target_id == target for r in state.attack_records):
                reason = f"{name}は前に襲えなかったから、今夜の襲撃候補は{other}でどう？"
            else:
                reason = f"私の襲撃候補は{other}。昼の投票では吊りにくそうだし。"
            answer(f"{name}も候補にしよう。{reason}")
        elif state.phase == Phase.NIGHT:
            # An acknowledgement is not a new proposal by the adviser.
            # Withdrawing the human's choice must still restore the AI plan.
            answer(f"{name}に賛成。今夜の候補に入れておくね。")
        else:
            answer(f"{name}に賛成。今夜までに議論が動いたら、もう一度考えよう。")
