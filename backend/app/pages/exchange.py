"""Short optional exchanges. Compose each reply only when its speaker has the floor."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from app.engine.state import ChatChannel
from app.pages.debate import Position
from app.pages.voices import tone

if TYPE_CHECKING:
    from app.pages.bots import Bots


class Exchange:
    def __init__(self, bots: Bots):
        self.bots = bots
        self.state = bots.state
        self.rng = random.Random(f"{bots.choice_seed}:discussion:{self.state.day}")
        self.topics: set[str] = set()
        self.next_at = min(len(bots._bots()), self.rng.randint(8, 11))
        self.limit = 2 if len(bots._bots()) >= 10 else 1
        self.pending: Position | None = None
        self.lead: Position | None = None
        self.speaker = ""

    def cancel(self) -> None:
        self.speaker = ""
        self.pending = self.lead = None

    def start(self, spoken: int, last: str) -> str:
        """Invite a seat that has spoken already. No announcement slots are taken."""
        if len(self.topics) >= self.limit or spoken < self.next_at:
            return ""
        bots = self.bots
        active = bots.debate.active()
        recent = next(
            (
                p
                for p in reversed(active)
                if p.day == self.state.day
                and p.actor == "p0"
                and p.target not in self.topics
                and p.target in bots.plans
                and p.direction == 1
            ),
            None,
        )
        if recent:
            self.lead = self.pending = recent
            bots.answered.add(recent.message_id)
            self.speaker = recent.target
            self.topics.add(recent.target)
        else:
            candidates = [
                pid
                for pid, target in bots.plans.items()
                if pid != last and target not in self.topics
            ]
            if not candidates:
                return ""
            # Prefer a live disagreement or a discrepancy over a stock prompt.
            first = {
                v.voter_id: v.target_id
                for v in self.state.vote_records
                if v.day == self.state.day - 1 and v.round == 1
            }
            disputed = {
                p.actor
                for p in active
                if p.intent == "declare"
                and p.day == self.state.day - 1
                and p.actor in first
                and first[p.actor] != p.target
            }
            topical = [p for p in candidates if bots.plans[p] in disputed]
            self.speaker = self.rng.choice(topical or candidates)
        self.next_at = spoken + self.rng.randint(7, 10)
        return self.speaker

    def _name(self, pid: str) -> str:
        return self.state.players[pid].name

    def _say(self, brief: str, plain: str, polite: str) -> str:
        # Use the seat's register first, then avoid repeating the same pattern.
        versions = {"brief": brief, "plain": plain, "polite": polite}
        preferred = versions[tone(self.speaker)]

        def shape(text: str) -> str:
            for player in self.state.players.values():
                if player.name:
                    text = text.replace(player.name, "＠")
            return text

        used = {
            shape(m.content)
            for m in self.state.chat_log
            if m.channel == ChatChannel.PUBLIC and m.day >= self.state.day - 2
        }
        return next((v for v in (preferred, *versions.values()) if shape(v) not in used), preferred)

    def _post(
        self,
        text: str,
        target: str,
        intent: str,
        sign: int,
        basis: str,
        evidence: Position | None = None,
    ) -> Position | None:
        if any(m.channel == ChatChannel.PUBLIC and m.content == text for m in self.state.chat_log):
            return None
        source = self.pending or evidence
        reply = source.message_id if source else None
        ref = evidence.message_id if evidence else None
        mid = self.bots.game.chat(
            self.speaker, text, reply_to=reply, references=[ref] if ref else []
        )
        pos = Position(mid, self.state.day, self.speaker, target, intent, sign, basis, reply, ref)
        self.bots.debate.register(pos)
        self.bots.answered.add(mid)
        self.bots.used_lines.add(text)
        return pos

    def _open(self, target: str, active: list[Position]) -> Position | None:
        name = self._name(target)
        day = self.state.day
        votes = [v for v in self.state.vote_records if v.day == day - 1 and v.voter_id == target]
        spoken = [p for p in active if p.actor == target and p.day == day - 1]
        claim = next((p for p in reversed(spoken) if p.intent == "declare"), None)
        if votes and claim and votes[0].target_id != claim.target:
            called, actual = self._name(claim.target), self._name(votes[0].target_id)
            text = self._say(
                f"{name}、{called}のはずが初票は{actual}。なぜ？",
                f"{name}、昨日は{called}って言ってたのに最初から{actual}に入れたの？",
                f"{name}、昨日の宣言は{called}でしたよね。初票を{actual}に変えた理由は？",
            )
            return self._post(text, target, "challenge", 1, "発言と初票のずれ", claim)
        if votes and votes[0].target_id != votes[-1].target_id:
            first, last = self._name(votes[0].target_id), self._name(votes[-1].target_id)
            text = self._say(
                f"{name}の票替え、{first}から{last}か。理由は？",
                f"昨日の決選で{name}が{first}から{last}に動いたの、ちょっと引っかかるな。",
                f"{name}、昨日{first}から{last}に票を移した理由を聞いてもいいですか？",
            )
            return self._post(text, target, "challenge", 1, "決選での票替え")
        old = next(
            (
                p
                for p in reversed(spoken)
                if any(
                    q.actor == target
                    and q.day == day
                    and q.target == p.target
                    and q.direction == -p.direction
                    for q in active
                )
            ),
            None,
        )
        if old:
            change = "庇ってた" if old.direction < 0 else "疑ってた"
            text = f"{name}、昨日は{self._name(old.target)}を{change}よね。どこで変わった？"
            return self._post(text, target, "challenge", 1, "意見の反転", old)
        same = [
            p
            for p in active
            if p.day == day and p.target == target and p.actor != self.speaker and p.direction > 0
        ]
        if same:
            first_call = same[0]
            who = self._name(first_call.actor)
            text = self._say(
                f"{who}と同じ。{name}が気になる。",
                f"{who}もそこ見てたんだ。私も{name}が気になってる。",
                f"{who}の意見、少しわかります。私も{name}が気になります。",
            )
            return self._post(text, target, "echo", 1, "同調", first_call)
        read = next((p for p in reversed(active) if p.actor == target and p.day == day), None)
        if read:
            verb = "疑う" if read.direction > 0 else "庇う"
            text = f"{name}が{self._name(read.target)}を{verb}理由、もう少し聞きたいな。"
            return self._post(text, target, "ask", 0, "根拠の確認", read)
        result = next(
            (
                r
                for r in reversed(self.state.public_result_claims)
                if r.target_id == target and r.is_werewolf and r.day == day
            ),
            None,
        )
        if result:
            who = self._name(result.claimant_id)
            text = self._say(
                f"{name}、{who}の黒に反論は？",
                f"{name}の話を先に聞こうよ。{who}から黒出てるけど、どう見る？",
                f"{who}から黒が出た{name}の意見も聞いておきたいです。",
            )
            return self._post(text, target, "ask", 0, "黒判定への反論")
        if votes:
            last = self._name(votes[-1].target_id)
            if votes[-1].target_id == self.speaker:
                return self._post(
                    f"{name}、昨日私に入れたよね。今も疑ってる？", target, "ask", 0, "自分への票"
                )
            mine = next(
                (
                    v
                    for v in reversed(self.state.vote_records)
                    if v.voter_id == self.speaker and v.day == day - 1
                ),
                None,
            )
            if mine and mine.target_id == votes[-1].target_id:
                return self._post(
                    f"{name}と昨日は同じ{last}票だけど、理由も一緒かな？",
                    target,
                    "ask",
                    0,
                    "投票理由",
                )
            text = self._say(
                f"{name}、昨日の{last}票は何狙い？",
                f"{name}って、昨日は最後に{last}に入れてたよね。決め手は何？",
                f"{name}、昨日最後に{last}へ投票した理由を聞かせてください。",
            )
            return self._post(text, target, "ask", 0, "投票理由")
        text = self._say(
            f"{name}が気になる。今どこ見てる？",
            f"今ちょっと{name}が気になるんだよね。誰を疑ってる？",
            f"{name}が少し気になります。今のところ誰が怪しいと思いますか？",
        )
        return self._post(text, target, "suspect", 1, "疑い")

    def _answer(self, lead: Position, choice: str, active: list[Position]) -> Position | None:
        pid = self.speaker
        name = self._name(choice)
        if lead.basis == "自分への票":
            if choice == lead.actor:
                text = self._say(
                    "まだ疑ってる。",
                    "うん、昨日の疑いはまだ残ってるよ。",
                    "はい、まだ気になるところがあります。",
                )
                return self._post(text, choice, "rebut", 1, "疑いの継続")
            return self._post(
                f"昨日よりは下がったよ。今は{name}の方が気になる。",
                choice,
                "revise",
                1,
                "候補の再検討",
            )
        if lead.basis == "黒判定への反論":
            source = next(
                (
                    r
                    for r in reversed(self.state.public_result_claims)
                    if r.target_id == pid and r.is_werewolf and r.day == self.state.day
                ),
                None,
            )
            if source:
                who = self._name(source.claimant_id)
                text = self._say(
                    f"{who}は偽。そこを信じる根拠は？",
                    f"私に黒を出すなら{who}は偽だよ。他の占いと比べてみて。",
                    f"私の立場では{who}は偽です。ほかの判定も見てほしいです。",
                )
                return self._post(text, source.claimant_id, "rebut", 1, "自分への黒判定")
        if lead.basis in ("決選での票替え", "投票理由", "発言と初票のずれ"):
            votes = [
                v
                for v in self.state.vote_records
                if v.day == self.state.day - 1 and v.voter_id == pid
            ]
            first, last = votes[0].target_id, votes[-1].target_id
            actual = first if lead.basis == "発言と初票のずれ" else last
            ballot = self._name(actual)
            rounds = {
                v.target_id
                for v in self.state.vote_records
                if v.day == self.state.day - 1 and v.round == votes[-1].round
            }
            if lead.basis == "決選での票替え" and first not in rounds:
                counts = [
                    v.target_id
                    for v in self.state.vote_records
                    if v.day == self.state.day - 1 and v.round == votes[-1].round - 1
                ]
                if counts and counts.count(first) < max(counts.count(p) for p in counts):
                    text = (
                        f"最後の決選に{self._name(first)}は残ってないよ。そこで{ballot}を選んだ。"
                    )
                    return self._post(text, pid, "explain", -1, "決選候補の制約")
            ballot_round = votes[0].round if lead.basis == "発言と初票のずれ" else votes[-1].round
            influence = self.bots.debate.ballot_sources.get((self.state.day - 1, ballot_round, pid))
            if influence and influence.target == actual:
                who = self._name(influence.actor)
                text = self._say(
                    f"{who}の指摘で{ballot}に変えた。",
                    f"あの時は{who}の話で考えが変わったんだ。それで{ballot}に入れた。",
                    f"{who}のこの発言で迷いが出て、{ballot}に票を変えました。",
                )
                return self._post(text, actual, "explain", 0, "前日の投票理由", influence)
            old = next(
                (
                    p
                    for p in active
                    if p.actor == pid
                    and p.day == self.state.day - 1
                    and p.target == actual
                    and p.direction > 0
                ),
                None,
            )
            if old:
                return self._post(
                    f"{ballot}は投票前から気にしてたよ。ここの発言を見て。",
                    actual,
                    "explain",
                    1,
                    "先に示した意見",
                    old,
                )
            lead_in = "宣言と違ったのは認める。" if lead.basis == "発言と初票のずれ" else ""
            if lead.basis == "決選での票替え":
                lead_in = "票を動かさないと決まらないと思った。"
            public = next(
                (
                    r
                    for r in reversed(self.state.public_result_claims)
                    if r.target_id == actual and r.is_werewolf and r.day < self.state.day
                ),
                None,
            )

            if public:
                claimant = "自分" if public.claimant_id == pid else self._name(public.claimant_id)
                why = f"{ballot}には{claimant}の黒が出てたから。"
            else:
                why = self._say(
                    f"{ballot}票は消去法。",
                    f"{ballot}を残す方が怖かったんだよね。",
                    f"{ballot}に入れましたが、最後まで迷いました。",
                )
            now = (
                ""
                if public
                else self.rng.choice((f"今は{name}に目が行く。", f"今日は{name}が気になる。"))
            )
            return self._post(
                lead_in + why + now,
                choice if now else actual,
                "explain",
                1 if now else 0,
                "現在の疑い" if now else "前日の投票理由",
            )
        old = next(
            (
                p
                for p in active
                if p.actor == pid
                and p.target == choice
                and p.direction > 0
                and p.day == self.state.day
            ),
            None,
        )
        if old:
            return self._post(
                f"さっきも言ったけど、私は{name}を疑ってる。そこは変わってないよ。",
                choice,
                "explain",
                1,
                "先に示した意見",
                old,
            )
        traits = self.bots.reasoning.traits[pid]
        if lead.intent == "echo":
            prefix = "同じ名前を重ねるだけ？ " if traits.contrarianism else "ちょっと待って。"
        elif lead.basis == "意見の反転":
            prefix = "昨日と見方が変わったのは確か。"
        elif lead.direction > 0:
            prefix = "疑い返すわけじゃないけど、" if choice == lead.actor else "私？ "
        else:
            prefix = ""
        result = next(
            (
                r
                for r in reversed(self.state.public_result_claims)
                if r.target_id == choice and r.is_werewolf
            ),
            None,
        )
        reason = f"{self._name(result.claimant_id)}の黒が気になるし、" if result else ""
        line = self._say(
            f"今は{name}を疑ってる。",
            f"今は{name}の方が気になるな。",
            f"現時点では{name}を疑っています。",
        )
        return self._post(prefix + reason + line, choice, "rebut", 1, "弁明中の疑い")

    def _respond(self, lead: Position, answer: Position, choice: str) -> Position | None:
        name = self._name(lead.target)
        same = self.speaker == lead.actor
        traits = self.bots.reasoning.traits[self.speaker]
        if answer.basis == "前日の投票理由" and choice == lead.target:
            text = self._say(
                f"{name}自身はどう見てた？",
                f"そこはわかった。{name}は今日どこを疑ってる？",
                f"{name}、昨日の票を踏まえて今日はどう考えていますか？",
            )
            return self._post(text, lead.target, "ask", 0, "再質問")
        if answer.basis == "決選候補の制約":
            text = f"あ、{name}の最初の候補はもう選べなかったのか。票替えは材料にしない。"
            return self._post(text, lead.target, "revise", -1, "決選候補の制約")
        if choice == lead.target:
            if lead.basis == "発言と初票のずれ":
                text = f"でも{name}、宣言から変えたきっかけはまだ聞けてないよ。"
            elif lead.basis == "黒判定への反論":
                text = f"{name}の立場ならそう言うよね。ほかに偽っぽく見えたところは？"
            elif lead.basis == "根拠の確認":
                text = f"{name}、誰を見てるかより理由が聞きたい。"
            else:
                text = self._say(
                    f"それでも{name}が気になる。",
                    f"うーん、まだ{name}の疑いは晴れないな。",
                    f"説明は読みましたが、まだ{name}が気になっています。",
                )
            return self._post(text, lead.target, "press", 1, lead.basis)
        if answer.target == choice and answer.direction > 0:
            other = self._name(choice)
            text = self._say(
                f"{other}か。そこは同感。",
                f"{name}の言う{other}、私も気になってる。",
                f"{other}が気になるという点では{name}に同意します。",
            )
            return self._post(text, choice, "echo", 1, "同調")
        if lead.intent == "echo" and not same and traits.contrarianism:
            text = f"{name}より、そこで話に乗った{self._name(lead.actor)}の方が気になる。"
            if choice == lead.actor:
                return self._post(text, choice, "counter", 1, "便乗への反論")
        if answer.basis == "先に示した意見":
            text = f"読み返した。{name}は確かに先に言ってるね。そこは納得。"
            return self._post(text, lead.target, "revise", -1, "先に示した意見")
        if lead.basis == "黒判定への反論":
            text = f"{name}の言い分はわかる。黒を出した側の信用も考えたい。"
        elif lead.intent == "echo":
            text = f"{name}に疑いが集まってるけど、同じ話を重ねても根拠は増えないよ。"
        elif same:
            text = f"いったん{name}は保留にする。今は{self._name(choice)}の方が気になる。"
        else:
            text = self._say(
                f"{name}はまだ残したい。",
                f"それだけで{name}を吊るのは早くない？",
                f"私は{name}を急いで吊る必要はないと思います。",
            )
        return self._post(text, lead.target, "defend", -1, "反論を考慮")

    def speak(self) -> str:
        """Return the next speaker, or close the thread and resume the normal order."""
        bots, pid = self.bots, self.speaker
        active = bots.debate.active()
        choices = [p for p in self.state.alive_ids() if p != pid]
        choice = bots._suspect(pid, choices)
        bots.plans[pid] = choice
        if self.lead is None:
            if choice not in self.topics:
                self.topics.add(choice)
                self.lead = self.pending = self._open(choice, active)
                if self.lead and choice in bots._bots():
                    self.speaker = choice
                    return choice
        elif self.pending == self.lead:
            self.pending = self._answer(self.lead, choice, active)
            others = [p for p in bots.plans if p not in (pid, self.lead.actor)]
            # A short answer can also end the topic without a verdict.
            if self.pending and self.pending.intent != "explain" and self.rng.random() < 0.18:
                self.cancel()
                return ""
            if self.pending and (others or self.lead.actor in bots._bots()):
                if self.lead.actor in bots._bots() and (not others or self.rng.random() < 0.45):
                    self.speaker = self.lead.actor
                else:
                    self.speaker = self.rng.choice(others)
                return self.speaker
        elif self.pending:
            self._respond(self.lead, self.pending, choice)
        self.cancel()
        return ""
