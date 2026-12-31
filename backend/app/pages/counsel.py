"""Local team agreements. Never feed a private plan to an unrelated seat."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.engine.game import GameController
from app.engine.phases import Phase
from app.engine.roles import RoleName as Role
from app.engine.state import ChatMessage


@dataclass
class Counsel:
    game: GameController
    reveal: str = "両方CO"
    votes: dict[int, str] = field(default_factory=dict)
    questions: dict[int, str] = field(default_factory=dict)
    avoid: set[str] = field(default_factory=set)
    notes: dict[int, list[str]] = field(default_factory=dict)
    acted: set[tuple[int, str]] = field(default_factory=set)

    def note(self, night: int, text: str) -> None:
        self.notes.setdefault(night, []).append(text)

    def mates(self) -> list[str]:
        state = self.game.state
        return [
            p.player_id
            for p in state.alive_players()
            if p.player_id != "p0"
            and p.role == state.players["p0"].role
            and p.role in (Role.FREEMASON, Role.WEREWOLF)
        ]

    def vote(self, actor: str, choices: list[str]) -> str | None:
        state = self.game.state
        target = self.votes.get(state.day)
        if target and actor in self.mates() and target in choices:
            return target
        return None

    def consult(self, message: ChatMessage, wolf_seer: str | None) -> str | None:
        state = self.game.state
        wolf = message.channel == "wolf"
        mates = self.mates()
        if not mates:
            return wolf_seer
        advisor = self.game.alpha_wolf_id if wolf and self.game.alpha_wolf_id in mates else mates[0]
        text = message.content.strip()
        day = state.day + int(state.phase in (Phase.NIGHT, Phase.DAWN, Phase.VOTE_RESULT))
        if "明日" in text and state.phase in (Phase.DISCUSSION, Phase.DAWN):
            day += 1
        night = max(0, day - 1)
        replies = []
        if not wolf:
            if text in ("賛成", "反対", "保留"):
                if text == "反対" and not any(
                    c.claimant_id == advisor for c in state.freemason_partner_claims
                ):
                    self.reveal = "潜伏"
                if text == "保留":
                    self.votes.pop(day, None)
                    self.questions.pop(day, None)
                replies.append(f"了解。CO方針は{self.reveal}。")
            mode = None
            if re.search("片方|一人だけ|片CO|片出し", text):
                mode = "片方CO"
            elif re.search("潜伏|伏せ|明かさない|COしない", text):
                mode = "潜伏"
            elif re.search("両方|二人|一緒|両CO|フルオープン", text):
                mode = "両方CO"
            if mode:
                if any(c.claimant_id == advisor for c in state.freemason_partner_claims):
                    replies.append("相方はもう公開済みだよ。")
                else:
                    self.reveal = mode
                    replies.append(
                        {
                            "潜伏": "これ以上は明かさず潜伏するよ。",
                            "片方CO": "私だけ共有COする。相方は伏せるね。",
                            "両方CO": "二人で共有COしよう。私からも相方を確認するよ。",
                        }[mode]
                    )
        elif re.search("騙|潜伏", text):
            if state.day or state.phase != Phase.NIGHT:
                replies.append("騙りの分担は初夜まで。今は既に出たCOを維持しよう。")
            elif re.search("全員潜伏|私が.*騙|自分が.*騙", text):
                wolf_seer = None
                replies.append("仲間は全員潜伏するよ。")
            else:
                choice = next((p for p in mates if state.players[p].name in text), None)
                wolf_seer = choice or wolf_seer or advisor
                replies.append(f"{state.players[wolf_seer].name}が占いを騙って、ほかは潜伏しよう。")
        for label, pattern, targets in [
            (
                "票合わせ",
                r"(?:指定|投票先|票合わせ|身内切り)[：:]?\s*{n}|{n}(?:さん)?(?:に|へ|を)(?:票|投票|吊ろう|身内切り)",
                self.votes,
            ),
            ("質問", r"質問[：:]\s*{n}|{n}(?:さん)?(?:に|へ)(?:質問|聞いて)", self.questions),
        ]:
            if label + "撤回" in text:
                targets.pop(day, None)
                replies.append(f"{day}日目の{label}は白紙に戻そう。")
                continue
            for pid, p in state.players.items():
                if not re.search(pattern.format(n=re.escape(p.name)), text):
                    continue
                if (
                    not p.alive
                    or (pid in mates or pid == "p0")
                    and not (wolf and "身内切り" in text)
                ):
                    replies.append(f"{p.name}は対象にできないよ。")
                elif label == "質問" and day == state.day and state.phase == Phase.DISCUSSION:
                    replies.append("質問の担当は夜に決めよう。")
                else:
                    targets[day] = pid
                    replies.append(
                        f"{day}日目の{label}は{p.name}で了解。"
                        + ("本人は別の人に投票するよ。" if pid in mates else "")
                    )
                break
        if not replies and not wolf and ("？" in text or "?" in text):
            replies.append(f"今の方針は{self.reveal}。指定や質問先も決めておく？")
        if replies:
            response = "".join(replies)
            self.note(night, response)
            self.game.chat(
                advisor, response, message.channel, reply_to=message.message_id, quote=text[:100]
            )
        return wolf_seer

    def morning(self) -> None:
        state = self.game.state
        day = state.day + 1
        for kind, table in [("票合わせ", self.votes), ("質問", self.questions)]:
            target = table.get(day)
            if target and not state.players[target].alive:
                del table[day]
                self.note(state.day, f"{state.players[target].name}が脱落したため{kind}を解除。")
        if not self.mates():
            self.note(state.day, "生存中の仲間はいません。")
