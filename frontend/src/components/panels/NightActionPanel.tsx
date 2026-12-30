import { useState } from "react";
import { resolveNight, submitNightAction } from "../../api/client";
import { useGameStore } from "../../state/gameStore";
import { targetAction, useSelectedTarget, type TargetProps } from "../council/targetAction";

export function NightActionPanel({ selection }: TargetProps = {}) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const action = view ? targetAction(view) : null;
  const turnKey = view ? `${view.day}:${view.phase}` : null;
  const [target, setTarget] = useSelectedTarget(action, turnKey, selection);
  const [submitting, setSubmitting] = useState(false);

  if (!view || !sessionId || view.phase !== "night") return null;

  const isAlive = view.players.find((p) => p.player_id === view.your_player_id)?.alive ?? false;
  if (!isAlive) {
    return (
      <div className="panel night-action-panel">
        <p>あなたは既に脱落しています。AIの夜が進行中です...</p>
      </div>
    );
  }

  if (!action || action.kind === "vote") {
    const waitingMessage =
      view.your_role === "werewolf"
        ? "アルファ人狼が襲撃先を決めています。人狼チャットで相談しましょう。"
        : "夜が更けています。AIたちが行動中です...";
    return (
      <div className="panel night-action-panel">
        <p>{waitingMessage}</p>
      </div>
    );
  }

  const actionType = action.kind;
  const handleSubmit = async () => {
    if (!target) return;
    setSubmitting(true);
    try {
      await submitNightAction(sessionId, actionType, target);
      setTarget("");
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "行動の送信に失敗しました");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSkip = async () => {
    setSubmitting(true);
    try {
      await resolveNight(sessionId);
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "処理に失敗しました");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="panel night-action-panel">
      <h3>夜の行動: {action.label}</h3>
      <select aria-label="夜の行動の対象" value={target} onChange={(e) => setTarget(e.target.value)} disabled={submitting}>
        <option value="">対象を選択...</option>
        {action.candidates.map((p) => (
          <option key={p.player_id} value={p.player_id}>
            {p.name}
          </option>
        ))}
      </select>
      <div className="night-action-panel__actions">
        <button className="btn btn--primary" disabled={!target || submitting} onClick={() => void handleSubmit()}>
          {action.label}
        </button>
        {actionType === "divine" && view.day === 0 && (
          <button className="btn" disabled={submitting} onClick={() => void handleSkip()}>
            占わずに進める
          </button>
        )}
      </div>
    </div>
  );
}
