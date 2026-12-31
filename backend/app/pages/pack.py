"""Private, advisory wolf chat in the browser simulation."""

from __future__ import annotations

from app.ai.reasoning.belief.utility import attack_utility
from app.engine.pack import pack_intent
from app.engine.roles import ROLE_DEFINITIONS, RoleName
from app.engine.state import ChatMessage
from app.pages.history_bots import HistoryBots


def consult_pack(bots: HistoryBots, message: ChatMessage) -> None:
    """Use the advising wolf's assessment. No access to guards or true enemy roles."""
    state = bots.state
    wolves = [p.player_id for p in state.players_by_role(RoleName.WEREWOLF) if p.alive]
    mates = [p for p in wolves if p != message.author_id]
    if not mates:
        return
    alpha = bots.game.alpha_wolf_id
    advisor = alpha if alpha in mates else mates[0]

    def answer(text: str) -> None:
        bots.game.chat(
            advisor, text, "wolf", reply_to=message.message_id, quote=message.content[:100]
        )

    intent, target = pack_intent(state, message)
    if intent == "retract":
        bots.pack_target = None
        answer("了解、いったん白紙に戻そう。")
        return
    if intent == "other":
        return

    options = [p for p in state.alive_ids() if p not in wolves]
    if not options:
        return
    inputs, _ = bots._assessment(advisor)
    scores = {p: attack_utility(inputs, p) for p in options}
    alternative = max(options, key=scores.__getitem__)
    other = state.players[alternative].name
    if intent == "avoid":
        if target and target == bots.pack_target:
            bots.pack_target = None
        answer("無理に狙うのはやめよう。他に狙いたい人はいる？")
    elif not target:
        answer(f"私の襲撃候補は{other}。候補があれば「襲撃先：名前」で教えて。")
    elif target not in options:
        answer("その相手は襲えないよ。生存中の仲間以外から選ぼう。")
    else:
        bots.pack_target = target
        name = state.players[target].name
        if scores[alternative] - scores[target] > 1.5:
            claim = inputs.claimed_roles.get(alternative)
            if claim:
                reason = f"{ROLE_DEFINITIONS[claim].label_ja}COの{other}を襲いたい。"
            elif inputs.fox_suspicion.get(target):
                reason = f"{name}は前に襲えなかったから、今夜の襲撃候補は{other}でどう？"
            else:
                reason = f"私の襲撃候補は{other}。昼の投票では吊りにくそうだし。"
            answer(f"{name}も候補にしよう。{reason}")
        else:
            answer(f"{name}に賛成。今夜までに議論が動いたら、もう一度考えよう。")
