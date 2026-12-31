import { useState } from "react";
import { castVote } from "../../api/client";
import { playCue } from "../../sound/audio";
import { useGameStore } from "../../state/gameStore";
import { ActionForm, ActionStatus } from "../council/PhaseEffects";
import { targetAction, useSelectedTarget, type TargetProps } from "../council/targetAction";

export function VotePanel({ selection }: TargetProps = {}) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const [submitting, setSubmitting] = useState(false);
  const [receipt, setReceipt] = useState<{ turn: string; text: string }>();
  const turnKey = view ? `${sessionId}:${view.day}:${view.vote_round}` : "";

  const action = view ? targetAction(view) : null;
  const [target, setTarget] = useSelectedTarget(action, turnKey, selection);

  if (!view || !sessionId || (view.phase !== "voting" && view.phase !== "runoff")) return null;
  if (!view.players.find((p) => p.player_id === view.your_player_id)?.alive) {
    return <ActionStatus phase={view.phase} text="あなたは既に脱落しています。AIの投票が進行中です..." />;
  }

  if (action?.kind !== "vote" || receipt?.turn === turnKey) {
    return <ActionStatus phase={view.phase} confirmed
      text={receipt?.turn === turnKey ? receipt.text : "投票しました。"}
      note="他のプレイヤーの投票を待っています..." />;
  }

  const handleVote = async () => {
    const candidate = action.candidates.find((p) => p.player_id === target);
    if (!candidate || submitting) return;
    setSubmitting(true);
    try {
      await castVote(sessionId, candidate.player_id);
      setReceipt({ turn: turnKey, text: candidate.name + "に投票しました" });
      playCue("vote");
      setTarget("");
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "投票に失敗しました");
    } finally {
      setSubmitting(false);
    }
  };

  return <ActionForm action={action} target={target} onSelect={setTarget} submitting={submitting}
    title={view.phase === "runoff" ? `決選投票 ${view.vote_round}回目` : "投票"}
    note={view.runoff_candidates.length > 0 ? "同数だったプレイヤーのみ" : undefined}
    onSubmit={() => void handleVote()} />;
}
