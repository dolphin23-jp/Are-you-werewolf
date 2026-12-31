"""Answers grounded in public chat, announced judgments and completed ballots."""

from __future__ import annotations

import re

from app.engine.roles import ROLE_DEFINITIONS, RoleName
from app.engine.state import ChatChannel, ChatMessage, GameState, PublicResultClaim

_WHY = re.compile("なぜ|どうして|理由|なんで|根拠|決め手|きっかけ")
_BALLOT = re.compile("投票|入れた|票先|票替え|票変え|決選|誰に入れ")
_SEER_TRUST = re.compile("信じ|信用|真目|真に|真だ|本物|真偽|真占い")


def _report(state: GameState, result: PublicResultClaim, why: bool) -> str:
    """Even a bluff must preserve the speaker's public story."""
    name = state.players[result.target_id].name
    color = "黒" if result.is_werewolf else "白"
    night = result.referenced_day if result.referenced_day is not None else result.day - 1
    if result.result_type == "medium":
        return f"{night}日目に処刑された{name}の霊媒結果は{color}だったよ。"
    when = "初夜" if night == 0 else f"{night}日目の夜"
    answer = f"{when}に占ったのは{name}。結果は{color}だよ。"
    if not why:
        return answer
    # Do not ascribe the selection to events that happened after that night.
    if night == 0:
        return f"初夜はまだ発言も投票もなかったから、まず{name}を選んだよ。結果は{color}。"
    votes = [v for v in state.vote_records if v.day == night and v.voter_id == result.target_id]
    if votes:
        other = state.players[votes[-1].target_id].name
        return answer + f"{other}への票をどう見るか、色を確かめたかったんだ。"
    return answer + "発言だけでは判断できなかったんだ。"


def _ballot(state: GameState, pid: str, day: int, why: bool) -> str:
    votes = [v for v in state.vote_records if v.day == day and v.voter_id == pid]
    if not votes:
        return "まだ投票は一度もしていないよ。" if day < 1 else f"{day}日目は投票していないよ。"
    last = votes[-1].target_id
    name = state.players[last].name
    history = "、".join(f"{v.round}回目は{state.players[v.target_id].name}" for v in votes)
    answer = (
        f"{day}日目の私の投票先は{name}だよ。"
        if len(votes) == 1
        else f"{day}日目の私の票だね。{history}だよ。"
    )
    if not why:
        return answer
    if votes[0].target_id != last:
        return answer + "決選で候補が絞られてから票を変えたんだ。"
    for result in state.public_result_claims:
        if result.target_id == last and result.is_werewolf and result.day <= day:
            if result.claimant_id == pid:
                return answer + f"私が{name}に黒を出していたから。"
            claimant = state.players[result.claimant_id].name
            return answer + f"{claimant}の黒判定を重く見たよ。"
    count = sum(
        m.author_id == last and m.day == day and m.channel == ChatChannel.PUBLIC
        for m in state.chat_log
    )
    if count <= 1:
        return answer + f"あの日の{name}の発言は{count}件で、考えが読めなかったんだ。"
    return answer + "黒と決め打てるほどの材料はなかったよ。"


def _seer_trust(state: GameState, pid: str) -> str:
    seers = [c.player_id for c in state.co_declarations if c.claimed_role == RoleName.SEER]
    if pid in seers:
        answer = "占い師は私だよ。"
        report = next(
            (
                r
                for r in reversed(state.public_result_claims)
                if r.claimant_id == pid and r.result_type == "seer"
            ),
            None,
        )
        if report:
            answer += _report(state, report, False)
        if len(seers) > 1:
            answer += "対抗の判定とも比べてほしい。"
        return answer
    for r in state.public_result_claims:
        if r.target_id == pid and r.is_werewolf and r.claimant_id in seers:
            return f"私に黒を出した{state.players[r.claimant_id].name}は偽物だよ。"
    if not seers:
        return "まだ占い師COが出ていないから、今は判断できないよ。"
    names = "、".join(state.players[p].name for p in seers)
    return f"{names}の判定を見ているよ。まだ真とは決めずに、霊媒結果と照らし合わせたい。"


def defend(state: GameState, pid: str) -> str | None:
    for result in state.public_result_claims:
        if result.target_id == pid and result.is_werewolf and result.result_type == "seer":
            claimant = state.players[result.claimant_id].name
            return f"{claimant}の黒判定には反対だよ。私から見れば{claimant}は偽物だ。"
    return None


def answer_question(
    state: GameState,
    pid: str,
    target: str,
    message: ChatMessage,
    subjects: dict[str, str],
    calls: dict[str, tuple[str, int]],
) -> str | None:
    """Return None for ordinary banter, which uses the historical phrase book."""
    text = message.content
    # The default player label is also a second-person pronoun in Japanese.
    # In a human question it refers to the addressee, not the player.
    if message.author_id == "p0" and state.players["p0"].name == "あなた":
        text = text.replace("あなた", "")
    why = bool(_WHY.search(text))
    # Resolve the real source. Client-supplied quote text is not evidence.
    source = next(
        (
            m
            for m in reversed(state.chat_log)
            if m.message_id == message.reply_to
            and m.author_id == pid
            and m.channel == ChatChannel.PUBLIC
        ),
        None,
    )
    mine = [r for r in state.public_result_claims if r.claimant_id == pid]
    quoted = next((r for r in mine if source and r.source_message_id == source.message_id), None)
    if ("占" in text or "誰が真" in text) and _SEER_TRUST.search(text):
        return _seer_trust(state, pid)
    if _BALLOT.search(text) and re.search(
        "昨日|前日|前の|前回|投票した|入れた|票替え|票変え|決選|日目", text
    ):
        date = re.search(r"(\d{1,2})日目", text)
        return _ballot(state, pid, int(date[1]) if date else state.day - 1, why)
    if re.search("反論|弁明|言い分|黒を出され|人狼なの|狼ですか", text):
        defense = defend(state, pid)
        if defense:
            return defense
        return "その疑いには納得していないよ。どの発言が気になったか教えてくれる？"
    report_question = re.search(
        "占った|占い先|占い結果|占って|占う|霊媒結果|判定|結果|黒を出|白を出|黒出し", text
    )
    if report_question or (quoted and why):
        named = next(
            (p for p, seat in state.players.items() if p != pid and seat.name in text), None
        )
        if named and not any(r.target_id == named for r in mine):
            name = state.players[named].name
            return f"私から{name}への判定は出していないよ。"
        if not mine:
            return "私が公表した判定はまだないよ。"
        # Prefer the exact report requested, including older quoted reports.
        mentioned = next(
            (r for r in reversed(mine) if state.players[r.target_id].name in text),
            None,
        )
        return _report(state, mentioned or quoted or mine[-1], why)
    claim = next((c.claimed_role for c in state.co_declarations if c.player_id == pid), None)
    if re.search("相方|共有の相手", text):
        for pair in state.freemason_partner_claims:
            if pair.claimant_id == pid:
                return f"私の相方は{state.players[pair.partner_id].name}だよ。"
            if pair.confirmed and pair.partner_id == pid:
                return f"私の相方は{state.players[pair.claimant_id].name}だよ。"
        return "私は相方を公表していないよ。"
    if re.search("役職|ＣＯ|CO|何者|占い師なの|霊媒師なの|狼なの", text, re.I):
        if claim:
            return f"私は{ROLE_DEFINITIONS[claim].label_ja}でCOしているよ。"
        return "まだ役職は明かしていないよ。"
    if "対抗" in text and claim == RoleName.SEER:
        return "対抗の言葉だけでは判断できないよ。私の結果とも比べてほしい。"
    if not why:
        return None
    # A follow-up on an old accusation should refer to the original subject,
    # even if the live ranking (and hence today's plan) has since changed.
    subject = subjects.get(source.message_id) if source else None
    if not subject:
        subject = next(
            (p for p, seat in state.players.items() if p != pid and seat.name in text),
            target,
        )
    name = state.players[subject].name
    for r in state.public_result_claims:
        if r.target_id == subject and r.is_werewolf:
            if r.claimant_id == pid:
                return f"私の占いで{name}は黒だったから。"
            claimant = state.players[r.claimant_id].name
            return f"{claimant}が{name}に黒を出したから。反論も聞いておきたい。"
    for author, (proposed, _) in calls.items():
        if proposed == subject:
            return f"{state.players[author].name}の吊り提案で{name}が気になったよ。"
    for vote in reversed(state.vote_records):
        if vote.voter_id == subject and vote.day == state.day - 1:
            other = state.players[vote.target_id].name
            return f"{name}が昨日{other}に入れたのが引っかかってる。"
    return f"まだ決め手はないよ。{name}が誰を疑っているのか聞いてみたい。"
