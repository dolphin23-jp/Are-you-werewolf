import { useState } from "react";
import { resolveNight, submitNightAction } from "../../api/client";
import { ROLE_LABELS, type GameView } from "../../api/types";
import { playCue } from "../../sound/audio";
import { useGameStore } from "../../state/gameStore";
import { privateRecords, recordTime } from "../council/intelRecords";
import { ActionForm, ActionStatus, Emblem } from "../council/PhaseEffects";
import { targetAction, useSelectedTarget, type TargetProps } from "../council/targetAction";

const titles = { divine: "占い", guard: "護衛", attack: "襲撃" };

interface NightProps extends TargetProps {
  onOpenPrivate?: () => void;
  onOpenRecords?: () => void;
}

function nightHint(view: GameView) {
  const { day, players, your_role: role } = view;
  switch (role) {
    case "hunter": return "護衛は1日目の夜からです。";
    case "medium": {
      const executed = players.find(p => p.death_cause === "executed" && p.death_day === day);
      if (!day) return "処刑後に自動で霊媒します。";
      return executed ? `${executed.name}の霊媒結果は朝に届きます。` : "処刑者がいないため霊媒はありません。";
    }
    case "werewolf": {
      if (!day) return "初夜は襲撃なし。作戦を相談しましょう。";
      const alpha = players.find(p => p.player_id === view.alpha_wolf_id);
      return alpha ? `${alpha.name}（α）が襲撃先を決定` : "襲撃先はアルファが決めます。";
    }
    case "freemason":
      return players.some(p => view.allies.includes(p.player_id) && p.alive)
        ? "相方と方針を相談できます。" : "相方は脱落。会話の履歴を確認できます。";
    case "fox": return "襲撃には耐えますが、占われると死亡します。";
    case "madman": return "夜の能力はありません。作戦を練りましょう。";
    default: return day ? "発言や投票を振り返りましょう。" : "朝から議論が始まります。";
  }
}

export function NightActionPanel({ selection, onOpenPrivate, onOpenRecords }: NightProps = {}) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const action = view?.phase === "night" ? targetAction(view) : null;
  const turnKey = view ? `${sessionId}:${view.day}:${view.phase}` : "";
  const [target, setTarget] = useSelectedTarget(action, turnKey, selection);
  const [submitting, setSubmitting] = useState(false);
  const [receipt, setReceipt] = useState<{ turn: string; text: string }>();

  if (!view || !sessionId || view.phase !== "night") return null;

  if (!view.players.find((p) => p.player_id === view.your_player_id)?.alive) {
    return <ActionStatus phase="night" text="あなたは既に脱落しています。AIの夜が進行中です..." />;
  }
  if (view.night_resolving || receipt?.turn === turnKey) {
    const confirmed = receipt?.turn === turnKey;
    return <ActionStatus phase="night" confirmed={confirmed}
      text={confirmed ? receipt.text : "ほかの参加者の行動を待っています…"} note={confirmed ? "夜明けを待っています…" : undefined} />;
  }
  const role = view.your_role;
  const kind = action?.kind;
  if (!role || kind === "vote") return null;
  const canSkip = kind === "divine" && view.day === 0;
  const submit = async (finish = false) => {
    if (submitting || (finish && action && !canSkip)) return;
    const candidate = finish ? null : action?.candidates.find(p => p.player_id === target);
    if (!finish && !candidate) return;
    setSubmitting(true);
    setError(null);
    try {
      if (candidate && kind) {
        await submitNightAction(sessionId, kind, candidate.player_id);
        setReceipt({ turn: turnKey, text: `${titles[kind]}先を${candidate.name}に決めました` });
        playCue(kind);
      } else {
        await resolveNight(sessionId);
        setReceipt({ turn: turnKey, text: canSkip ? "初夜の占いを見送りました" : "今夜の行動を終えました" });
      }
      setTarget("");
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "行動の送信に失敗しました");
    } finally {
      setSubmitting(false);
    }
  };

  const records = privateRecords(view);
  const proposed = new Set(records.filter(r => r.kind === "proposal").map(r => r.target));
  const proposal = proposed.size > 1 ? `襲撃候補 ${proposed.size}人` : proposed.size
    ? "襲撃候補 " + view.players.find(p => proposed.has(p.player_id))?.name : undefined;
  const wolf = role === "werewolf";
  const privateChat = wolf || role === "freemason";
  const open = privateChat ? onOpenPrivate : onOpenRecords;
  const shortcut = open && <button type="button" className="btn night-shortcut"
    onClick={open} disabled={submitting}>
    {privateChat ? ROLE_LABELS[role] + "チャット" : "推理メモを開く"}
  </button>;

  if (!action || !kind) {
    return <div className="panel ritual-form night-action-panel night-rest" aria-busy={submitting}
      data-action={wolf ? "attack" : "rest"}>
      <h3><Emblem kind={wolf ? "attack" : "night"} />{ROLE_LABELS[role]}の夜</h3>
      <p className="night-hint">{nightHint(view)}</p>
      {proposal && <p className="night-proposals">{proposal}</p>}
      {shortcut}
      <button className="btn btn--primary night-finish" type="button" disabled={submitting}
        onClick={() => void submit(true)}>{submitting ? "進行中…" : "夜を終える"}</button>
    </div>;
  }

  const optionNote = (id: string) => {
    const previous = records.find(r => r.target === id);
    if (previous?.kind === "proposal") return "候補";
    if (previous?.kind === "guard" && previous.night === view.day - 1) return "前夜護衛";
    if (previous?.kind === "seer") return recordTime(previous, true) + (previous.black ? "・黒" : "・白");
  };

  return <ActionForm action={action} title={titles[kind] + "先"} target={target}
    onSelect={setTarget} submitting={submitting} onSubmit={() => void submit()}
    optionNote={optionNote}
    note={proposal}
    shortcut={wolf && shortcut}
    onSkip={canSkip ? () => void submit(true) : undefined} />;
}
