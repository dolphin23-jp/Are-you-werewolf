"""Seeded, browser-local opponents. No model, network, or server dependencies."""

from __future__ import annotations

import random

from app.ai.execution_plan import verification_plan, village_plan
from app.engine.game import GameController
from app.engine.roles import RoleName as Role
from app.engine.state import ChatChannel, ChatMessage, DeathCause
from app.pages.counsel import Counsel
from app.pages.debate import Debate, Position
from app.pages.phrases import PhraseBook
from app.pages.reasoning import BrowserReasoning, action_scores
from app.pages.voices import tone


class Bots:
    def __init__(self, game: GameController, seed: int | None = None):
        self.game = game
        self.team = Counsel(game)
        self.followups: dict[tuple[int, str], str] = {}
        self.book: PhraseBook | None = None
        self.pack_target: str | None = None
        self.state = game.state
        self.rng = random.Random(None if seed is None else f"pages-{seed}")
        self.choice_seed = seed if seed is not None else self.rng.getrandbits(64)
        self.reasoning = BrowserReasoning(self.state, self.choice_seed)
        self.debate = Debate(self.state)
        self.plans: dict[str, str] = {}
        self.answered: set[str] = set()
        self.used_lines: set[str] = set()
        # Decide who will bluff once per game. A liar does not get to consult
        # the actual seer's results or see any other faction's night actions.
        wolves = [p for p in self._bots() if self._role(p) == Role.WEREWOLF]
        self.wolf_seer = self.rng.choice(wolves) if wolves else None
        self.madman_claim = self.rng.choice([Role.SEER, Role.MEDIUM])

    def _bots(self) -> list[str]:
        return [
            p.player_id
            for p in self.state.alive_players()
            if p.player_id != "p0" and not p.is_human
        ]

    def _role(self, pid: str) -> Role:
        return self.state.players[pid].role

    def _name(self, pid: str) -> str:
        return self.state.players[pid].name

    def _allies(self, pid: str) -> list[str]:
        role = self._role(pid)
        if role not in (Role.WEREWOLF, Role.FREEMASON):
            return []
        return [p.player_id for p in self.state.players_by_role(role) if p.player_id != pid]

    def _claim(self, pid: str) -> Role | None:
        if pid == self.wolf_seer:
            return Role.SEER
        role = self._role(pid)
        if role == Role.MADMAN:
            return self.madman_claim
        return role if role in (Role.SEER, Role.MEDIUM, Role.FREEMASON) else None

    def _night_target(
        self, pid: str, action: str, choices: list[str], claims: dict[str, Role]
    ) -> str:
        seat = self.reasoning.think(pid)
        scores = action_scores(seat, action)

        def pick(pool: list[str]) -> str:
            best = max(scores[p] for p in pool)
            return self.rng.choice([p for p in pool if scores[p] == best])

        if action in ("divine", "guard"):
            plan = seat.verification
            if not plan.targets:
                plan = verification_plan(self.state, pid, self._role(pid))
            choices = plan.shortlist(choices)
        if action == "divine":
            seen = {r.target_id for r in self.state.divine_records if r.seer_id == pid}
            fresh = [p for p in choices if p not in seen]
            gray = [p for p in fresh if p not in claims]
            return pick(gray or fresh or choices)
        if action == "attack":
            if self.pack_target in choices:
                return self.pack_target
            proposed = self.state.pack_candidates.get((self.state.day, pid))
            if proposed in choices:
                return proposed
            priority = [p for p in choices if p in claims]
            pool = priority if priority and self.rng.random() < 0.65 else choices
            return pick(pool)
        priority = [p for p in choices if claims.get(p) in (Role.SEER, Role.MEDIUM)]
        return pick(priority or choices)

    def attack(self) -> None:
        """Commit the AI alpha's decision, once any consultation is over."""
        pid = self.game.alpha_wolf_id
        if self.state.pending_attack is not None or self.state.players[pid].is_human:
            return
        targets = [p for p in self.state.alive_ids() if self._role(p) != Role.WEREWOLF]
        claims = {c.player_id: c.claimed_role for c in self.state.co_declarations}
        allowed = [p for p in targets if p not in self.team.avoid]
        target = self._night_target(pid, "attack", allowed or targets, claims)
        # Do not overwrite an earlier candidate with the final choice.
        plan = f"今夜は{self._name(target)}に決めたよ。"
        if self.pack_target == target:
            plan = "提案どおり、" + plan
        elif self.pack_target:
            suggested = self._name(self.pack_target)
            if self.pack_target not in targets:
                plan = f"{suggested}はもういないから、" + plan
            else:
                plan = f"{suggested}の案も考えたけど、" + plan
                plan += (
                    "役職を名乗った人を先に落としたい。"
                    if target in claims
                    else "ここを残す方がリスクが高そうだ。"
                )
        if not allowed:
            plan += "ほかに生存中の襲撃先がないため、回避できなかった。"
        elif self.team.avoid:
            plan += "反対の出た相手は外したよ。"
        elif (
            self.state.pack_candidates.get((self.state.day, pid), target) != target
            and not self.pack_target
        ):
            plan += "相談後に生存者と過去の襲撃を再評価したよ。"
        if self._role("p0") == Role.WEREWOLF:
            self.team.note(self.state.day, plan)
        self.game.chat(pid, plan, "wolf")
        self.game.submit_night_action(pid, "attack", target)

    def night(self, *, defer_attack: bool = False) -> None:
        state = self.state
        alive = state.alive_ids()
        claims = {c.player_id: c.claimed_role for c in state.co_declarations}
        for pid in self._bots():
            role = self._role(pid)
            others = [p for p in alive if p != pid]
            if role == Role.SEER and state.pending_divine is None:
                # Pages gives everyone a playable first discussion, including a
                # human fox. Apply the same opening restriction for every role.
                legal = [
                    p for p in others if p != state.first_victim_id and (state.day or p != "p0")
                ]
                if legal:
                    target = self._night_target(pid, "divine", legal, claims)
                    self.game.submit_night_action(pid, "divine", target)
            elif role == Role.FREEMASON:
                if any(p in alive for p in self._allies(pid)):
                    text = "朝になったら二人で共有COしよう。相方の確認もよろしく。"
                    if state.day:
                        subject = self.rng.choice(others)
                        if pid in self.team.mates():
                            subject = self.team.questions.setdefault(state.day + 1, subject)
                            text = f"明日は{self._name(subject)}の投票理由を聞くね。"
                        else:
                            self.followups[state.day + 1, pid] = subject
                            text = f"明日は{self._name(subject)}の投票理由を聞きたいな。"
                    elif pid in self.team.mates():
                        self.team.note(0, text)
                    self.game.chat(pid, text, "freemason")
            elif role == Role.WEREWOLF:
                if state.day == 0:
                    text = "占いを騙るよ。仲間への票も、必要なら遠慮しないで。"
                    if pid != self.wolf_seer:
                        text = "潜伏するね。初日はあまり庇い合わずにいこう。"
                    self.game.chat(pid, text, "wolf")
                elif not defer_attack and pid == self.game.alpha_wolf_id:
                    self.attack()
            elif role == Role.HUNTER and state.day and state.pending_guard is None:
                target = self._night_target(pid, "guard", others, claims)
                self.game.submit_night_action(pid, "guard", target)

    def discussion(self) -> list[str]:
        self.plans.clear()
        self.used_lines.clear()
        speakers = self._bots()
        self.rng.shuffle(speakers)
        # Announcements early, followed by a short second round for replies.
        speakers.sort(key=lambda p: self._claim(p) is None)
        order = speakers + self.rng.sample(speakers, min(4, len(speakers)))
        day = self.state.day
        if day in self.team.votes or day in self.team.questions:
            for mate in self.team.mates():
                order.insert(len(speakers), mate)
        for (when, actor), target in self.followups.items():
            if (
                when == day
                and actor in speakers
                and self.state.players[target].alive
                and order.count(actor) == 1
            ):
                order.append(actor)
        return order

    def _bluff(self, pid: str, claim: Role) -> tuple[str, bool] | None:
        state = self.state
        last = state.day - 1
        if claim == Role.MEDIUM:
            for d in state.death_records:
                if d.day == last and d.cause == DeathCause.EXECUTED:
                    return d.player_id, self.rng.random() < 0.35
            return None
        # Everyone sees whether two people died overnight, but not which was
        # cursed. A fake seer must be ready to explain a possible double death.
        corpses = [
            d.player_id
            for d in state.death_records
            if d.day == last and d.cause != DeathCause.EXECUTED
        ]
        used = {r.target_id for r in state.public_result_claims if r.claimant_id == pid}
        if len(corpses) == 2:
            options = [p for p in corpses if p != state.first_victim_id and p not in used]
            if options:
                return self.rng.choice(options), False
        candidates = [p for p in state.alive_ids() if p != pid and p not in used]
        if not candidates:
            return None
        target = self.rng.choice(candidates)
        black = target not in self._allies(pid) and self.rng.random() < (0.2 if last == 0 else 0.45)
        return target, black

    def _announce(self, pid: str) -> bool:
        state = self.state
        claim = self._claim(pid)
        if claim is None:
            return False
        debut = not any(c.player_id == pid for c in state.co_declarations)
        if claim == Role.FREEMASON:
            partner = self._allies(pid)[0]
            if partner == "p0":
                if self.team.reveal == "潜伏":
                    return False
                if self.team.reveal == "片方CO":
                    if debut:
                        source = self.game.chat(pid, "共有者CO。相方の名前は今は伏せます。")
                        self.game.co(pid, claim, source)
                        return True
                    return False
            if not debut and (
                partner != "p0" or any(c.claimant_id == pid for c in state.freemason_partner_claims)
            ):
                return False
            if self.book and any(
                pair.claimant_id == partner and pair.partner_id == pid
                for pair in state.freemason_partner_claims
            ):
                text = self.book.say(self, pid, "confirm", partner)
            elif self.book and self.book.rng.random() < 0.6:
                text = self.book.say(self, pid, "first_shared", partner)
            else:
                text = "共有者CO。" + (
                    self.book.pick(self, "partner", partner)
                    if self.book
                    else f"相方は{self._name(partner)}です。"
                )
            source = self.game.chat(pid, text)
            self.game.co(pid, claim, source)
            self.game.claim_freemason_partner(pid, partner, source)
            return True

        if any(r.claimant_id == pid and r.day == state.day for r in state.public_result_claims):
            return False
        last = state.day - 1
        if self._role(pid) == claim:
            records = state.divine_records if claim == Role.SEER else state.medium_records
            result = next(((r.target_id, r.is_werewolf) for r in records if r.day == last), None)
        else:
            result = self._bluff(pid, claim)
        if result is None:
            if debut and claim == Role.MEDIUM:
                text = self._line(
                    [
                        "霊媒師CO。明日、処刑された人の色を伝えるよ。",
                        "私は霊媒師です。初日のうちに出ておきます。",
                    ]
                )
                if self.book:
                    text = self.book.pick(self, "medium_co")
                source = self.game.chat(pid, text)
                self.game.co(pid, claim, source)
                return True
            return False
        target, black = result
        name, color = self._name(target), "黒" if black else "白"
        if self.book:
            prefix = self.book.pick(self, "seer_co") if debut and claim == Role.SEER else ""
            topic = f"{claim.value}_{'black' if black else 'white'}"
            text = prefix + self.book.pick(self, topic, target)
            text += self.book.report_comment(self, pid, target, black, claim)
        elif claim == Role.SEER:
            text = ("占い師CO。" if debut else "") + f"昨夜の占いは{name}、結果は{color}。"
            if black:
                text += f"{name}の弁明を聞きたい。"
            elif not state.players[target].alive:
                text += "今朝の死体と重なったね。"
        else:
            text = f"霊媒結果、昨日処刑された{name}は{color}だったよ。"
        source = self.game.chat(pid, text)
        if debut:
            self.game.co(pid, claim, source)
        self.game.public_result(pid, claim, target, black, source, referenced_day=last)
        return True

    def _decision_rng(self, pid: str, action: str) -> random.Random:
        # Repeated questions and non-binding previews must use the same
        # tie-break as the decision, without consuming the dialogue RNG.
        state = self.state
        return random.Random(f"{self.choice_seed}:{state.day}:{state.vote_round}:{pid}:{action}")

    def _suspect(self, pid: str, choices: list[str]) -> str:
        agreed = self.team.vote(pid, choices)
        if agreed:
            return agreed
        seat = self.reasoning.think(pid)
        plan = seat.plan
        if not plan.targets and not seat.link_context:
            plan = village_plan(self.state, pid, self._role(pid))
        choices = plan.shortlist(choices)
        preferred = seat.state.current_execution_target
        scores = action_scores(seat, "vote")
        best = max(scores[p] for p in choices)
        if preferred in choices and scores[preferred] < best:
            # The engine kept its incumbent despite a small score change.
            baseline = preferred
        else:
            tied = [p for p in choices if scores[p] == best]
            previous = self.plans.get(pid)
            baseline = (
                previous if previous in tied else self._decision_rng(pid, "vote").choice(tied)
            )
        review = self.debate.compare(seat, baseline, scores, {p: scores[p] for p in choices})
        self.debate.record(pid, review, self.plans.get(pid))
        return review.choice

    def _reply(self, pid: str) -> ChatMessage | None:
        for msg in reversed(self.state.chat_log):
            if msg.day != self.state.day:
                break
            if msg.channel != ChatChannel.PUBLIC or msg.message_id in self.answered:
                continue
            addressed = self._name(pid) in msg.content and "？" in msg.content
            if self.book and addressed and msg.author_id != "p0":
                # "ハルト、ノゾミを占った理由は？" is for the seer, not the subject.
                first = min(
                    (msg.content.index(p.name), p.player_id)
                    for p in self.state.players.values()
                    if p.name in msg.content
                )
                addressed = first[1] == pid
            if msg.author_id == "p0" or (msg.author_id != pid and addressed):
                self.answered.add(msg.message_id)
                return msg
        return None

    def _line(self, lines: list[str]) -> str:
        text = self.rng.choice([t for t in lines if t not in self.used_lines] or lines)
        self.used_lines.add(text)
        return text

    def _custom_line(self, pid: str, target: str, reply: ChatMessage | None) -> str | None:
        return None

    def _ask_reason(self, subject: str) -> str:
        state = self.game.state
        name = self._name(subject)
        last = next(
            (
                v
                for v in reversed(state.vote_records)
                if v.day == state.day - 1 and v.voter_id == subject
            ),
            None,
        )
        if not last:
            return f"{name}、今は誰が気になる？"
        target = self._name(last.target_id)
        return (
            f"{name}、昨日の{target}への投票理由を聞かせて？",
            f"{name}、昨日はどうして{target}を選んだの？",
            f"{name}、昨日{target}に入れた決め手は何だった？",
        )[state.day % 3]

    def _reconsider(self, pid: str, target: str) -> bool:
        """Let a change surface in conversation without announcing private scores."""
        review = self.debate.last_review.get(pid)
        if not review or review.choice != target or target == review.baseline:
            return False
        src = next(
            (
                e.position
                for e in review.effects
                if e.position.day == self.state.day
                and e.weight > 0
                and e.position.direction > 0
                and e.position.target == target
                and e.position.intent != "echo"
            ),
            None,
        )
        if not src or any(
            p.reply_to == src.message_id and p.intent == "echo" for p in self.debate.active()
        ):
            return False
        # Only acknowledge an earlier preference if it really was said.
        old = next(
            (
                p
                for p in reversed(self.debate.active())
                if p.actor == pid and p.direction > 0 and p.day == self.state.day
            ),
            None,
        )
        name, author = self._name(target), self._name(src.actor)
        if old and old.target != target:
            text = f"さっきは{self._name(old.target)}を疑ったけど、{author}の話で今は{name}寄り。"
        else:
            text = {
                "brief": f"{author}の指摘で{name}が気になった。",
                "plain": f"そこ見てなかった。{author}の話を聞くと{name}も気になるな。",
                "polite": f"{author}の発言で少し見方が変わりました。{name}が気になります。",
            }[tone(pid)]
        if text in self.used_lines:
            return False
        mid = self.game.chat(pid, text, reply_to=src.message_id)
        self.used_lines.add(text)
        self.debate.register(
            Position(mid, self.state.day, pid, target, "echo", 1, "意見変更", src.message_id)
        )
        return True

    def speak(self, player_id: str, reply: ChatMessage | None = None) -> None:
        pid = player_id
        if pid not in self._bots() or (reply is None and self._announce(pid)):
            return
        state = self.state
        candidates = [p for p in state.alive_ids() if p != pid]
        self.debate.last_review.pop(pid, None)
        target = self._suspect(pid, candidates)
        self.plans[pid] = target
        name = self._name(target)
        verdicts = [r for r in state.public_result_claims if r.target_id == target]
        ballots = [v for v in state.vote_records if v.voter_id == target and v.day == state.day - 1]
        if reply is None and pid in self.team.mates() and (state.day, pid) not in self.team.acted:
            self.team.acted.add((state.day, pid))
            question = self.team.questions.get(state.day)
            lines = []
            if self.team.vote(pid, candidates):
                lines.append(f"今日は{name}に投票するつもり。")
            if question in candidates and pid == self.team.mates()[0]:
                lines.append(self._ask_reason(question))
            if lines:
                self.game.chat(pid, "".join(lines))
                return
        if not reply and (state.day, pid) in self.followups:
            asked = self.followups.pop((state.day, pid))
            if asked in candidates:
                self.game.chat(pid, self._ask_reason(asked))
                return
        reply = reply or self._reply(pid)
        if not reply and self.book:
            reply = self.book.respond_to_call(self, pid)
        if not reply and self._reconsider(pid, target):
            return
        custom = self._custom_line(pid, target, reply)
        if custom is not None:
            text = custom
        elif reply and "占い師を信じてる" in reply.content:
            seers = [
                c.player_id
                for c in state.co_declarations
                if c.claimed_role == Role.SEER and c.player_id != pid
            ]
            if seers:
                pick = self._name(self.rng.choice(seers))
                text = f"今のところ{pick}かな。明日の結果も見て考えたい。"
            else:
                text = "まだ判断できないな。初日犠牲者が占い師の可能性もあるし。"
        elif reply and self._name(pid) in reply.content:
            text = self._line(
                [
                    f"私は{name}に入れるよ。票が割れても変えるつもりはない。",
                    f"今は{name}が気になる。決め手が欲しいから、もう少し話を聞かせて。",
                    f"疑っているのは{name}。でも、便乗してくる人も気になるな。",
                ]
            )
        elif len({r.is_werewolf for r in verdicts}) == 2:
            text = f"{name}の判定が割れてる。ここを吊れば、霊媒結果で占い師を絞れそう。"
        elif any(r.is_werewolf for r in verdicts):
            source = next(r.claimant_id for r in verdicts if r.is_werewolf)
            text = self._line(
                [
                    f"{self._name(source)}の黒を信じるなら、今日は{name}に投票したい。",
                    f"{name}に黒か。身内切りもあるし、占いの真偽はまだ決め打てないな。",
                    f"黒が出た{name}、今いちばん疑ってる人は誰？",
                ]
            )
        elif ballots:
            other = self._name(ballots[-1].target_id)
            text = f"{name}、昨日{other}に投票した決め手を教えてほしい。"
        elif verdicts:
            text = f"{name}に白が出ても、占い師が偽物なら囲いかもしれないね。"
        else:
            text = self._line(
                [
                    f"{name}はどの占い師を信じてる？　理由も聞きたいな。",
                    f"票を合わせる前に、{name}の意見を聞かせて。",
                    f"今は{name}を疑ってる。明日まで残るなら占ってほしい。",
                    f"狐のことも忘れないで。私は{name}の発言を読み直すよ。",
                    f"私は{name}に投票するつもり。反対の人はいる？",
                    f"{name}、もし今日の投票が割れたら誰に入れる？",
                ]
            )
        if (
            custom is None
            and reply
            and reply.author_id == "p0"
            and self._name(pid) not in reply.content
        ):
            text = (
                self.rng.choice(
                    ["その話で思ったんだけど、", "ちょっと待って。", "私の意見もいい？ "]
                )
                + text
            )
        if not reply and any(
            m.author_id == pid and m.channel == "public" and m.content == text
            for m in state.chat_log
        ):
            if ballots:
                prior = self._name(ballots[-1].target_id)
                text = f"{name}、昨日は{prior}に投票したよね。今日も同じ考え？"
            elif state.day > 1:
                text = f"昨日の議論も踏まえて、今は{name}の発言をもう少し見たい。"
            else:
                text = f"{name}、今は誰を疑ってる？"
        self.game.chat(
            pid,
            text,
            reply_to=reply.message_id if reply else None,
            quote=reply.content[:100] if reply else None,
        )

    def vote(self) -> None:
        for pid in self._bots():
            choices = self.state.votable_ids(pid)
            if choices and pid not in self.state.pending_votes:
                self.game.vote(pid, self._suspect(pid, choices))
