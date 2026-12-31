"""Reversible village tactics shared by the server and the offline players.

Use public reports as conditional stories, never as hard solver constraints.
Keep the suspect ranking intact: an excellent wolf suspect can be a bad ballot.
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from app.ai.seer_evaluation import Reading, compare_executions, no_spare_rope, read_seers
from app.engine.roles import ROLE_DEFINITIONS, Team
from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, GameState
from app.engine.state import DeathCause as D


@dataclass(frozen=True)
class Plan:
    targets: frozenset[str] = frozenset()
    reason: str = ""

    def shortlist(self, choices: list[str]) -> list[str]:
        return [p for p in choices if p in self.targets] or choices


def _lw_claims(state: GameState, alive: set[str]) -> set[str]:
    claims: set[str] = set()
    for line in state.chat_log:
        if line.channel != ChatChannel.PUBLIC or line.author_id not in alive:
            continue
        text = re.sub(r"\s+", "", line.content).upper()
        if re.fullmatch(r"(?:LW|ラストウルフ)CO[!！。]*", text):
            claims.add(line.author_id)
        elif re.match(r"(?:(?:LW|ラストウルフ)CO)?撤回", text):
            claims.discard(line.author_id)
    return claims


def _plausible_lw(state: GameState, alive: set[str]) -> set[str]:
    executed = sum(d.cause == D.EXECUTED for d in state.death_records)
    if executed < ROLE_DEFINITIONS[R.WEREWOLF].count - 1:
        return set()
    claimed = _lw_claims(state, alive)
    return claimed if len(claimed) == 1 else set()


def _grey_vote(state: GameState, claims: dict[str, R]) -> bool:
    for line in reversed(state.chat_log):
        if (
            line.day != state.day
            or line.channel != ChatChannel.PUBLIC
            or claims.get(line.author_id) != R.FREEMASON
        ):
            continue
        text = line.content.strip()
        if re.search(r"撤回|指定|やめ|中止|しない|反対|なし|以外|[?？]|>>|明日|昨日", text):
            return False
        if re.search(r"グレラン(?:で(?:す|いいです)?|します|にします|よね)?[。!！]*$", text):
            return True
    return False


def _curse_seen(state: GameState) -> bool:
    # The individual causes of overnight deaths are private.
    deaths = Counter(d.day for d in state.death_records if d.cause in (D.ATTACKED, D.CURSED))
    return bool(deaths[0]) or any(n >= 2 for n in deaths.values())


def _medium_lw(state: GameState, pid: str, role: R, claims: dict[str, R]) -> bool:
    reports = state.public_result_claims
    mediums = {p for p, r in claims.items() if r == R.MEDIUM}
    executed = {d.player_id for d in state.death_records if d.cause == D.EXECUTED}
    dead_blacks = {
        r.target_id
        for r in reports
        if r.result_type == "medium"
        and r.claimant_id in mediums
        and r.is_werewolf
        and r.target_id in executed
    }
    needed = ROLE_DEFINITIONS[R.WEREWOLF].count - 1
    if role == R.MEDIUM:
        dead_blacks = {
            r.target_id for r in state.medium_records if r.medium_id == pid and r.is_werewolf
        }
        return len(dead_blacks) == needed
    return len(mediums) == 1 and len(dead_blacks) == needed


def village_plan(
    state: GameState,
    pid: str,
    role: R,
    *,
    known_wolves: frozenset[str] = frozenset(),
    nonwolves: frozenset[str] = frozenset(),
    fox_possible: bool = True,
    one_wolf: bool = False,
    readings: dict[str, Reading] | None = None,
    pressure: bool | None = None,
    feasible: Callable[[str | None], bool] | None = None,
) -> Plan:
    if ROLE_DEFINITIONS[role].team != Team.VILLAGE or len(state.players) != 17:
        return Plan()
    alive = set(state.alive_ids())
    legal = set(state.votable_ids(pid))
    if pid not in alive or len(legal) < 2:
        return Plan()
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = {p for p in alive if claims.get(p) == R.SEER}
    reports = state.public_result_claims
    last = _medium_lw(state, pid, role, claims)
    blacks = {r.target_id for r in reports if r.result_type == "seer" and r.is_werewolf}
    live_blacks = {
        r.target_id
        for r in reports
        if r.claimant_id in seers
        and r.result_type == "seer"
        and r.is_werewolf
        and r.target_id in alive
    }
    confirmed = known_wolves & alive
    cleared: set[str] = set()
    if role == R.SEER:
        own = [r for r in state.divine_records if r.seer_id == pid]
        confirmed = confirmed | {r.target_id for r in own if r.is_werewolf and r.target_id in alive}
        cleared = {r.target_id for r in own if not r.is_werewolf}
    if role == R.FREEMASON:
        cleared.update(p.player_id for p in state.players_by_role(role) if p.player_id != pid)
    if len(confirmed) > 1 or (confirmed and not confirmed <= legal):
        return Plan()
    # On opening day distinguish a shared grey vote from a vote on a
    # disputed result. A clear black or a private finding takes precedence.
    if state.day == 1 and not confirmed and not state.runoff_candidates:
        whites = {r.target_id for r in reports if r.result_type == "seer" and not r.is_werewolf}
        grey = legal - set(claims) - whites - blacks - cleared
        if grey and not (blacks - whites) and _grey_vote(state, claims):
            return Plan(
                frozenset(grey), "共有のグレラン方針に沿い、COと占い判定のない位置から選ぶ。"
            )
    if not fox_possible or _curse_seen(state):
        # Remove the hold. A private result outranks a public report.
        if confirmed & legal:
            return Plan(frozenset(confirmed & legal), "狐死亡後は判明した狼を狙う。")
        if (
            last
            and (role != R.SEER or pid in seers)
            and len(seers) == 1
            and len(live_blacks) == 1
            and live_blacks <= legal - cleared - nonwolves - set(claims)
        ):
            return Plan(
                frozenset(live_blacks), "狐死亡。霊結果と生存占いの黒が一致するLW候補を狙う。"
            )
        return Plan()
    # With only one execution left, a draw or a decisive vote needs a different policy.
    if len(alive) < 5:
        return Plan()
    # A last-wolf claim before enough executions is impossible. Conflicting
    # claimants should not be able to exempt one another from a ballot.
    declared = _plausible_lw(state, alive)
    possible_black = (live_blacks - nonwolves - cleared) | confirmed
    risk = declared | (possible_black if last or one_wolf else set())
    # Compare seer cuts with disputed blacks only when a spare rope is
    # unlikely. Never pre-empt a private wolf, an LW hold or a runoff.
    if (
        len(seers) >= 2
        and role != R.SEER
        and not state.runoff_candidates
        and not (declared or confirmed or last or one_wolf)
        and (pressure if pressure is not None else no_spare_rope(state))
    ):
        views = readings if readings is not None else read_seers(state)
        checks = {
            r.target_id: r.is_werewolf
            for r in state.medium_records
            if role == R.MEDIUM and r.medium_id == pid
        }
        never_black = (
            nonwolves
            | cleared
            | {pid}
            | {d.player_id for d in state.death_records if d.cause != D.EXECUTED}
        )

        def possible(p: str | None) -> bool:
            if p is not None:
                results = views[p].verdicts
                if sum(results.values()) > ROLE_DEFINITIONS[R.WEREWOLF].count:
                    return False
                if any(
                    (black and t in never_black) or (t in checks and checks[t] != black)
                    for t, black in results.items()
                ):
                    return False
            return feasible is None or feasible(p)

        candidates = (seers | (possible_black - set(claims))) & (legal - cleared)
        comparison = compare_executions(views, candidates, possible=possible)
        target = comparison.preferred()
        if target:
            name = state.players[target].name
            if target in views:
                reasons = views[target].reasons
                basis = f"{reasons[0]}。" if views[target].credit < 0 and reasons else ""
                return Plan(
                    frozenset({target}),
                    f"占い切りは{name}。{basis}真を失う危険と各視点で黒を吊れる見込みを比較。",
                )
            return Plan(
                frozenset({target}),
                f"各占い視点で比較し、真占いを失う危険を避けて黒候補の{name}を吊る。",
            )
    if not (risk & legal) or (confirmed and not confirmed <= risk):
        return Plan()
    # A white in one story need not be clear of fox in another. Prefer
    # unclaimed seats still unexamined by at least one surviving seer.
    pool = legal - risk - set(claims) - cleared
    if not pool:
        return Plan()
    inspected = {(r.claimant_id, r.target_id) for r in reports if r.result_type == "seer"}
    unknown = {p for p in pool if not seers or any((a, p) not in inspected for a in seers)}
    # When two options preserve all live stories, keep a disputed black
    # for verification before spending a rope on it.
    safe = unknown or pool
    return Plan(
        frozenset(safe - blacks or safe), "LW候補を飼い、狐が残る場合に備えて別の候補を先に吊る。"
    )


def verification_plan(state: GameState, pid: str, role: R) -> Plan:
    """Test the held suspect or the rival claim while a curse is possible."""
    if role not in (R.SEER, R.HUNTER) or len(state.players) != 17 or _curse_seen(state):
        return Plan()
    alive = set(state.alive_ids())
    if len(alive) < 4 or pid not in alive:
        return Plan()
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = {p for p in alive if claims.get(p) == R.SEER}
    claim = _plausible_lw(state, alive) - {pid}
    if claim and len(seers) == 1 and not claim & seers:
        # Protecting the test target prevents a bite from mimicking a curse.
        target = next(iter(claim))
        already_read = any(
            r.claimant_id in seers and r.result_type == "seer" and r.target_id == target
            for r in state.public_result_claims
        )
        if not already_read and (role == R.HUNTER or pid in seers):
            if role == R.HUNTER:
                return Plan(frozenset(claim), "LWCO先を護衛し、占いと襲撃の重なりを防ぐ。")
            if not any(r.seer_id == pid and r.target_id == target for r in state.divine_records):
                return Plan(frozenset(claim), "LWCO先を占い、狐の吊り逃れを検証する。")
    if role != R.SEER or pid not in seers or not _medium_lw(state, pid, role, claims):
        return Plan()
    seen = {r.target_id: r.is_werewolf for r in state.divine_records if r.seer_id == pid}
    fresh = alive - set(seen) - {pid}
    if any(seen.get(p) for p in alive):
        rivals = fresh & seers
        if rivals:
            return Plan(frozenset(rivals), "生存狼を発見済み。対抗占いの狐騙りを検証する。")
    else:
        disputed = {
            r.target_id
            for r in state.public_result_claims
            if r.claimant_id in seers - {pid}
            and r.result_type == "seer"
            and r.is_werewolf
            and r.target_id in fresh
        }
        if disputed:
            return Plan(frozenset(disputed), "対抗の黒を占い、LW候補かどうかを確認する。")
    return Plan()
