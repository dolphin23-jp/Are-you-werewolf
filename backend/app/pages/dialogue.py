"""Answers grounded in public chat, announced judgments and completed ballots."""

from __future__ import annotations

import re

from app.engine.roles import ROLE_DEFINITIONS, RoleName
from app.engine.state import ChatChannel, ChatMessage, GameState, PublicResultClaim
from app.pages.voices import tone

_WHY = re.compile("なぜ|どうして|理由|なんで|根拠|決め手|きっかけ")
_BALLOT = re.compile("投票|入れた|票先|票替え|票変え|票を変え|決選|誰に入れ")
_SEER_TRUST = re.compile(
    "誰と見|誰で見|誰だと思|どっち|誰が真|信じ|信用|真目|真に|真だ|本物|真偽|真占い"
)


def _say(pid: str, brief: str, plain: str, polite: str) -> str:
    """Voice changes the phrasing only. All three lines share the same public facts."""
    voice = tone(pid)
    if voice == "brief":
        return brief
    return polite if voice == "polite" else plain


def address(state: GameState, pid: str, other: str) -> str:
    """Use honorifics for names, never for the speaker or the default human pronoun."""
    if other == pid:
        return "私"
    name = state.players[other].name
    if tone(pid) == "polite" and name != "あなた" and not name.endswith("さん"):
        return f"{name}さん"
    return name


def _report(state: GameState, result: PublicResultClaim, why: bool) -> str:
    """Even a bluff must preserve the speaker's public story."""
    pid = result.claimant_id
    name = address(state, pid, result.target_id)
    color = "黒" if result.is_werewolf else "白"
    night = result.referenced_day if result.referenced_day is not None else result.day - 1
    if result.result_type == "medium":
        return _say(
            pid,
            f"{night}日目の霊媒結果。{name}は{color}。",
            f"{night}日目に処刑された{name}の霊媒結果は{color}だったよ。",
            f"{night}日目に処刑された{name}ですね。霊媒結果は{color}です。",
        )
    when = "初夜" if night == 0 else f"{night}日目の夜"
    answer = _say(
        pid,
        f"{when}の占いは{name}、{color}。",
        f"{when}に占ったのは{name}。結果は{color}だよ。",
        f"{when}に{name}を占いました。結果は{color}です。",
    )
    if not why:
        return answer
    # Do not ascribe the selection to events that happened after that night.
    if night == 0:
        return answer + _say(
            pid,
            "まだ議論の前。決め手はなかった。",
            "あの時はまだ誰も話してなかったし、深い理由はないよ。",
            "議論も投票も始まる前でしたから、特に疑っていたわけではありません。",
        )
    votes = [v for v in state.vote_records if v.day == night and v.voter_id == result.target_id]
    if votes:
        other = address(state, pid, votes[-1].target_id)
        return answer + _say(
            pid,
            f"{other}への票が気になった。",
            f"{name}が{other}に入れたのが引っかかってね。",
            f"{name}が{other}に投票した理由が気になったんです。",
        )
    return answer + _say(
        pid,
        "発言だけでは読めなかった。",
        "話を聞いても判断がつかなかったんだ。",
        "発言だけで判断するのは難しいと思いました。",
    )


def _ballot(state: GameState, pid: str, day: int, why: bool) -> str:
    votes = [v for v in state.vote_records if v.day == day and v.voter_id == pid]
    if not votes:
        if day < 1:
            return _say(pid, "まだ投票前だ。", "まだ投票してないよ。", "まだ投票していません。")
        return _say(
            pid,
            f"{day}日目は投票していない。",
            f"{day}日目は誰にも入れてないよ。",
            f"{day}日目の投票には参加していません。",
        )
    last = votes[-1].target_id
    name = address(state, pid, last)
    if len(votes) == 1:
        answer = _say(
            pid,
            f"{day}日目は{name}に一票。",
            f"{day}日目に私が入れたのは{name}だよ。",
            f"{day}日目は{name}に投票しました。",
        )
    else:
        history = "、".join(f"{v.round}回目は{state.players[v.target_id].name}" for v in votes)
        answer = _say(
            pid,
            f"{day}日目。{history}。",
            f"{day}日目の票だね。{history}だよ。",
            f"{day}日目の投票ですね。{history}です。",
        )
    if not why:
        return answer
    if any(v.target_id != last for v in votes):
        return answer + _say(
            pid,
            "決選で選び直した。",
            "決選で候補が絞られてから票を変えたんだ。",
            "決選に残った候補の中で、もう一度考え直しました。",
        )
    for result in state.public_result_claims:
        if result.target_id == last and result.is_werewolf and result.day <= day:
            if result.claimant_id == pid:
                return answer + _say(
                    pid,
                    "私の判定は黒。",
                    f"私が{name}に黒を出していたからね。",
                    "自分の黒判定に従いました。",
                )
            claimant = address(state, pid, result.claimant_id)
            return answer + _say(
                pid,
                f"{claimant}の黒判定が決め手。",
                f"{claimant}の黒判定を重く見たよ。",
                f"{claimant}が出した黒判定を重視しました。",
            )
    count = sum(
        m.author_id == last and m.day == day and m.channel == ChatChannel.PUBLIC
        for m in state.chat_log
    )
    if count <= 1:
        detail = "発言は一度だけだった" if count else "発言がなかった"
        return answer + _say(
            pid,
            f"{detail}。考えが読めなかった。",
            f"{detail}から、何を考えているのかわからなかったんだ。",
            f"{detail}ので、考えがつかめませんでした。",
        )
    return answer + _say(
        pid,
        "決め手はなかった。",
        "黒と決め打てるほどの材料はなかったよ。",
        "ただ、黒だと確信していたわけではありません。",
    )


def _seer_trust(state: GameState, pid: str) -> str:
    seers = [c.player_id for c in state.co_declarations if c.claimed_role == RoleName.SEER]
    if pid in seers:
        answer = _say(pid, "占い師は私だ。", "占い師は私だよ。", "占い師は私です。")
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
            answer += _say(
                pid,
                "対抗の結果と比べて。",
                "対抗の判定とも比べてほしい。",
                "対抗の方の判定とも比べてみてください。",
            )
        return answer
    for r in state.public_result_claims:
        if r.target_id == pid and r.is_werewolf and r.claimant_id in seers:
            name = address(state, pid, r.claimant_id)
            return _say(
                pid,
                f"{name}は偽物。私に黒を出した。",
                f"私に黒を出した{name}は偽物だよ。",
                f"私に黒を出した{name}は、私から見れば偽物です。",
            )
    if not seers:
        return _say(
            pid,
            "まだ占い師の名乗りはない。",
            "まだ誰も占い師だと言ってないから、判断できないよ。",
            "占い師の名乗りがないので、今は判断できません。",
        )
    names = "、".join(address(state, pid, p) for p in seers)
    return _say(
        pid,
        f"{names}の真偽は保留。霊媒結果を見たい。",
        f"{names}の判定を霊媒結果と比べてから考えたいな。",
        f"{names}の判定と霊媒結果が合うか、まず確かめたいです。",
    )


def defend(state: GameState, pid: str) -> str | None:
    for result in state.public_result_claims:
        if result.target_id == pid and result.is_werewolf and result.result_type == "seer":
            claimant = address(state, pid, result.claimant_id)
            return _say(
                pid,
                f"私に黒を出した{claimant}は偽物だ。",
                f"{claimant}の黒判定には納得できないよ。私から見れば偽物だ。",
                f"私から見れば{claimant}は偽物です。私への黒判定は信じないでください。",
            )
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
        "昨日|前日|前の|前回|投票した|入れた|票替え|票変え|票を変え|決選|日目", text
    ):
        date = re.search(r"(\d{1,2})日目", text)
        return _ballot(state, pid, int(date[1]) if date else state.day - 1, why)
    if re.search("反論|弁明|言い分|黒を出され|黒を出したけど|人狼なの|狼ですか", text):
        defense = defend(state, pid)
        if defense:
            return defense
        return _say(
            pid,
            "どの発言を疑ってる？",
            "その疑いには納得していないよ。どの発言が気になったの？",
            "理由を聞かせてください。私のどの発言が気になりましたか？",
        )
    report_question = re.search(
        "占った|占い先|占い結果|占って|占う|霊媒結果|判定|結果|黒を出|白を出|黒出し", text
    )
    if report_question or (quoted and why):
        named = next(
            (p for p, seat in state.players.items() if p != pid and seat.name in text), None
        )
        if named and not any(r.target_id == named for r in mine):
            name = address(state, pid, named)
            return _say(
                pid,
                f"{name}の判定は出していない。",
                f"私から{name}への判定は出していないよ。",
                f"{name}の判定は出していないので、私からは何とも言えません。",
            )
        if not mine:
            return _say(
                pid,
                "公表した判定はまだない。",
                "私が公表した判定はまだないよ。",
                "公表した判定はまだないんです。",
            )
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
                partner = pair.partner_id
            elif pair.confirmed and pair.partner_id == pid:
                partner = pair.claimant_id
            else:
                continue
            name = address(state, pid, partner)
            return _say(
                pid, f"相方は{name}。", f"私の相方は{name}だよ。", f"私の相方は{name}です。"
            )
        return _say(
            pid,
            "相方は公表していない。",
            "私は相方を公表していないよ。",
            "私からは相方の名前を公表していません。",
        )
    if re.search("役職|ＣＯ|CO|何者|占い師なの|霊媒師なの|狼なの", text, re.I):
        if claim:
            role = ROLE_DEFINITIONS[claim].label_ja
            return _say(
                pid, f"{role}でCOした。", f"私は{role}でCOしてるよ。", f"{role}でCOしています。"
            )
        return _say(
            pid,
            "役職は明かしていない。",
            "まだ役職は明かしていないよ。",
            "役職はまだ明かしていないんです。",
        )
    if "対抗" in text and claim == RoleName.SEER:
        return _say(
            pid,
            "私の結果と比べて。",
            "対抗の話だけじゃなくて、私の結果とも比べてほしいな。",
            "対抗の方の発言と私の判定を照らし合わせてみてください。",
        )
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
    name = address(state, pid, subject)
    for r in state.public_result_claims:
        if r.target_id == subject and r.is_werewolf:
            if r.claimant_id == pid:
                return _say(
                    pid,
                    f"私の判定では{name}は黒。",
                    f"私が{name}に黒を出したからだよ。",
                    f"私の判定で{name}が黒だったからです。",
                )
            claimant = address(state, pid, r.claimant_id)
            return _say(
                pid,
                f"{claimant}が{name}に黒を出した。反論を聞きたい。",
                f"{claimant}が{name}に黒を出したから。反論も聞いておきたい。",
                f"{claimant}の黒判定が気になります。{name}の言い分も聞きたいです。",
            )
    for author, (proposed, _) in calls.items():
        if proposed == subject:
            speaker = address(state, pid, author)
            return _say(
                pid,
                f"{speaker}が{name}を吊ろうと言ったから。",
                f"{speaker}の吊り提案で{name}が気になったんだ。",
                f"{speaker}が{name}の処刑を提案したのがきっかけです。",
            )
    for vote in reversed(state.vote_records):
        if vote.voter_id == subject and vote.day == state.day - 1:
            other = address(state, pid, vote.target_id)
            return _say(
                pid,
                f"昨日の{name}の票。{other}に入れていた。",
                f"{name}が昨日{other}に入れたのが引っかかってる。",
                f"昨日、{name}が{other}に投票した理由が気になっています。",
            )
    return _say(
        pid,
        f"まだ決め手はない。{name}の疑い先を聞きたい。",
        f"まだ決め手はないよ。{name}が誰を疑っているのか聞いてみたい。",
        f"まだ判断に迷っています。{name}は誰を疑っているのでしょうか。",
    )
