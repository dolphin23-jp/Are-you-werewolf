"""Optional table talk. Scheduling and familiarity depend only on public play.

The dial values are design choices, not estimates of alignment or measured human
banter rates. Only a posted line can start a thread. No event here is evidence.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from app.ai.personalities import Personality
from app.ai.reaction_context import BLACK, CONFLICT, PRESS, SOCIAL, norm
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, GameState


@dataclass(frozen=True)
class Style:
    start: float
    play: float
    probe: float
    manner: str


STYLES = {
    "冷静な論客": Style(0.5, 0.4, 1.3, "言葉の前提や言い間違いをさらっと拾う"),
    "元気なムードメーカー": Style(1.9, 1.6, 0.5, "場をほぐし、他の人も混ざれる話を振る"),
    "慎重な観察者": Style(0.4, 0.5, 1.4, "誰が話に乗ったか、少し遅れて触れる"),
    "自信家のリーダー": Style(1.2, 1.0, 1.3, "大げさに言って反応を見る"),
    "疑り深い探偵": Style(0.6, 0.7, 1.8, "急に乗ってきた人や話の切り替わりに目を向ける"),
    "優しい世話役": Style(1.0, 1.5, 0.5, "いじられた人をさりげなくフォローする"),
    "皮肉屋の理系": Style(0.9, 1.4, 1.1, "言葉尻を拾って軽く茶化す"),
    "熱血な正義漢": Style(1.2, 1.1, 1.2, "一人に集中しそうなら話をそらす"),
    "のんびり屋": Style(1.5, 1.3, 0.4, "場の空気をのんびり楽しむ"),
    "策略家": Style(0.8, 0.9, 1.6, "とぼけて相手の出方をうかがう"),
    "新人風の初々しさ": Style(0.9, 1.3, 0.8, "冗談を少し真に受けて戸惑う"),
    "ベテランの古参": Style(0.9, 0.9, 0.9, "初日らしいノリに短く付き合う"),
    "陽気なお調子者": Style(2.0, 1.7, 0.5, "自分も笑いの種にして遊ぶ"),
    "無口な実務家": Style(0.3, 0.4, 0.6, "ごく短い一言で落とす"),
    "情熱的な扇動家": Style(1.3, 1.2, 1.6, "軽口を少し大げさに広げる"),
    "素朴な聞き手": Style(0.9, 1.4, 0.9, "言葉の意味を素直に聞き返す"),
    "長考する参謀": Style(0.4, 0.5, 1.1, "少し前の話を思い出したように拾う"),
}

# A loose question may lead to real discussion, but commitments, claims and
# reports must use the validated full turn. Never turn a joke into a ballot.
_RESERVED = re.compile(
    r"占|霊|共有|狩|狼|狂人|狐|村人|仲間|相方|役職|護衛|呪殺|柱|村目|"
    r"白|黒|[●○〇◯]|指定|票|入れ[るた]|吊|処刑|判定|撤回|噛|対抗|結果|CO",
    re.I,
)
_CRISIS = re.compile("指定|決め打|対抗出|撤回|呪殺|CCO|パンダ|吊ろ|吊りたい", re.I)
_HOOK = re.compile(
    "便乗|乗[るっ]|乗り|余裕|急に|本気|マジ|まじ|冗談|逃げ|誘導|気にな|違和感|怪し|疑|なんで|なぜ|引っかか"
)
_RESOLVED = re.compile("冗談だ|ネタだ|取り消|勘違い|納得|誤解|ごめん|撤回")


def public_today(state: GameState) -> list[ChatMessage]:
    return [m for m in state.chat_log if m.day == state.day and m.channel == ChatChannel.PUBLIC]


def openness(state: GameState, lines: Sequence[ChatMessage]) -> float:
    """Chance of one optional slot per wave, never a quota of public messages."""
    alive = len(state.alive_ids())
    if alive <= 6 or not lines:
        return 0
    recent = [norm(m.content) for m in lines[-6:]]
    if any(_CRISIS.search(t) or BLACK.search(t) for t in recent[-3:]):
        return 0
    if sum(bool(PRESS.search(t) or CONFLICT.search(t)) for t in recent) >= 3:
        return 0
    # Use only the count of publicly visible morning deaths, never their causes.
    deaths = sum(p.death_day == state.day - 1 and not p.alive for p in state.players.values())
    if state.day == 1 and deaths > 1 and len(lines) < alive:
        return 0
    if state.day > 1 and len(lines) < alive and deaths != 2:
        # Yesterday's execution plus a normal single night death.
        return 0
    if any(r.day == state.day and r.is_werewolf for r in state.public_result_claims):
        return 0.07
    if len(lines) >= 5 * alive:
        return 0.06
    if state.day == 1:
        return 0.93 if len(lines) < alive else 0.76
    return 0.26 if state.day <= 3 and alive >= 10 else 0.09


@dataclass(frozen=True)
class Aside:
    kind: str  # start | play | probe
    root: str
    snapshot: int
    source: ChatMessage | None = None

    def valid(self, line: str, state: GameState, pid: str) -> bool:
        t = norm(line)
        if not t or t in ("-", "...") or len(line) > 26 or _RESERVED.search(t.replace("面白", "")):
            return False
        if self.kind != "probe" and (PRESS.search(t) or CONFLICT.search(t) or "誘導" in t):
            return False
        if self.kind == "probe" and not (_HOOK.search(t) or "?" in t):
            return False
        lines = public_today(state)
        since = lines[self.snapshot :]
        if len(since) > 2 or not openness(state, lines):
            return False
        if any(state.players[pid].name in m.content or PRESS.search(m.content) for m in since):
            return False
        if self.source and any(m.reply_to == self.source.message_id for m in since):
            return False
        # Do not publish a prepared aside across a new claim, result or correction.
        ids = {m.message_id for m in since}
        return not any(e.source_message_id in ids for e in state.speech_events)


@dataclass
class SocialTable:
    seed: int | None
    # Posted public message -> (thread root, kind). Probes remain eligible for
    # normal responses. Other lines leave the optional queue after one chance.
    posts: dict[str, tuple[str, str]] = field(default_factory=dict)
    considered: set[str] = field(default_factory=set)
    contacts: dict[tuple[str, str], int] = field(default_factory=dict)
    impressions: dict[str, tuple[int, str, str]] = field(default_factory=dict)
    events: list[dict[str, str | int]] = field(default_factory=list)

    quiet_ids: set[str] = field(default_factory=set)

    def choose(
        self,
        state: GameState,
        lines: list[ChatMessage],
        personas: Mapping[str, Personality],
        eligible: Collection[str],
        *,
        closing: bool = False,
    ) -> tuple[str, Aside] | None:
        """One chance per topic. Each listener can pass, play, or take interest."""
        n = len(lines)
        chance = openness(state, lines)
        if not chance:
            return None
        recent = lines[-7:]
        source = next((m for m in reversed(recent) if m.message_id in self.quiet_ids), None)
        if source is None:
            source = next(
                (
                    m
                    for m in reversed(recent)
                    if state.players[m.author_id].is_human
                    and SOCIAL.search(m.content)
                    and not _RESERVED.search(norm(m.content))
                    and not PRESS.search(m.content)
                ),
                None,
            )
        if source and (
            source.message_id in self.considered
            or any(m.reply_to == source.message_id for m in recent)
        ):
            source = None
        root, parent = "", ""
        if source:
            self.considered.add(source.message_id)
            root, parent = self.posts.get(source.message_id, (source.message_id, "start"))
        rng = random.Random(f"{self.seed}:social:{state.day}:{n}")
        if rng.random() >= chance * (0.22 if closing else 1):
            return None
        counts = Counter(m.author_id for m in lines if m.message_id in self.posts)
        recent_speakers = {m.author_id for m in lines[-2:]}
        options: list[tuple[float, str, str]] = []
        starters: list[tuple[float, str]] = []
        for pid in sorted(eligible):
            if pid in recent_speakers or counts[pid] >= 3:
                continue
            name = state.players[pid].name
            if any(name in m.content and PRESS.search(m.content) for m in recent):
                continue
            persona = personas[pid]
            style = STYLES[persona.name]
            activity = persona.talkativeness / (1 + counts[pid])
            if state.day > 1:
                activity *= 1.5 if style.start < 1 else 0.7
            listen = random.Random(f"{self.seed}:listener:{state.day}:{pid}:{n}")
            if source and source.author_id != pid:
                familiar = self.contacts.get((pid, source.author_id), -9) >= state.day - 1
                # A second reply only if something about the exchange stands out.
                hook = parent == "play" or bool(_HOOK.search(source.content))
                if hook and listen.random() < 0.012 * style.probe:
                    options.append((listen.random(), pid, "probe"))
                elif parent == "start" and listen.random() < 0.065 * style.play * (
                    1.6 if familiar else 1
                ):
                    options.append((listen.random(), pid, "play"))
            starters.append((listen.expovariate(activity * style.start), pid))
        if options:
            _, pid, kind = min(options)
            return pid, Aside(kind, root, n, source)
        if not starters or closing or any(m.message_id in self.quiet_ids for m in lines[-2:]):
            return None
        return min(starters)[1], Aside("start", "", n)

    def posted(self, state: GameState, message: ChatMessage, aside: Aside) -> None:
        mid, pid = message.message_id, message.author_id
        root = aside.root or mid
        self.posts[mid] = root, aside.kind
        if aside.kind != "probe":
            self.quiet_ids.add(mid)
        self.events.append(
            dict(
                day=message.day,
                message_id=mid,
                root=root,
                kind=aside.kind,
                player_id=pid,
                lag=len(public_today(state)) - 1 - aside.snapshot,
            )
        )
        if aside.source is None:
            return
        other = aside.source.author_id
        if aside.kind == "play":
            self.contacts[pid, other] = self.contacts[other, pid] = state.day
        elif aside.kind == "probe":
            # Each observer gets at most one unscored, expiring cue.
            # Never broadcast a suspicion or count laughter as independent support.
            self.impressions[pid] = state.day, other, mid

    def reminder(self, state: GameState, pid: str) -> str:
        if pid not in self.impressions:
            return ""
        day, other, mid = self.impressions[pid]
        if day != state.day or not state.players[other].alive:
            return ""
        lines = public_today(state)
        index = next((i for i, m in enumerate(lines) if m.message_id == mid), -1)
        if index < 0 or len(lines) - index > 14:
            return ""
        if any(
            m.author_id == other or m.reply_to == mid or _RESOLVED.search(m.content)
            for m in lines[index + 1 :]
        ):
            return ""
        return f"自分の軽い探り[{mid}]は未確認。返答がなくても黒要素にせず、別の材料があれば照合。"


def strategy(role: RoleName) -> str:
    return {
        RoleName.WEREWOLF: "軽口への便乗や仲間への不自然な擁護で目立たないか考える。",
        RoleName.MADMAN: "冗談めいた誘導が味方に向かう危険も見る。",
        RoleName.FOX: "話に混ざる場合は、寡黙と目立ちすぎの両方を避ける。",
        RoleName.HUNTER: "気楽に話す場合も護衛の意図を透かさない。",
    }.get(role, "軽い探りの返答は、実際の主張や票と合わせて検討。")
