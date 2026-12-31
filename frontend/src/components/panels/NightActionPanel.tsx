import { useState } from "react";
import { resolveNight, submitNightAction } from "../../api/client";
import { playCue } from "../../sound/audio";
import { useGameStore } from "../../state/gameStore";
import { ActionForm, ActionStatus } from "../council/PhaseEffects";
import { targetAction, useSelectedTarget, type TargetProps } from "../council/targetAction";

const titles = { divine: "占い", guard: "護衛", attack: "襲撃" };

export function NightActionPanel({ selection }: TargetProps = {}) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const action = view ? targetAction(view) : null;
  const turnKey = view ? `${sessionId}:${view.day}:${view.phase}` : "";
  const [target, setTarget] = useSelectedTarget(action, turnKey, selection);
  const [submitting, setSubmitting] = useState(false);
  const [receipt, setReceipt] = useState<{ turn: string; text: string }>();

  if (!view || !sessionId || view.phase !== "night") return null;

  if (!view.players.find((p) => p.player_id === view.your_player_id)?.alive) {
    return <ActionStatus phase="night" text="あなたは既に脱落しています。AIの夜が進行中です..." />;
  }
  if (receipt?.turn === turnKey) {
    return <ActionStatus phase="night" confirmed text={receipt.text} note="夜明けを待っています…" />;
  }
  if (!action || action.kind === "vote") {
    const waitingMessage =
      view.your_role === "werewolf" && view.day > 0
        ? "アルファ人狼が襲撃先を決めています。人狼チャットで相談しましょう。"
        : "夜が更けています。AIたちが行動中です...";
    return <ActionStatus phase="night" text={waitingMessage} />;
  }

  const kind = action.kind;
  const canSkip = kind === "divine" && view.day === 0;
  const submit = async (skip = false) => {
    const candidate = action.candidates.find((p) => p.player_id === target);
    if (submitting || (skip ? !canSkip : !candidate)) return;
    setSubmitting(true);
    try {
      if (skip) {
        await resolveNight(sessionId);
        setReceipt({ turn: turnKey, text: "初夜の占いを見送りました" });
      } else if (candidate) {
        await submitNightAction(sessionId, kind, candidate.player_id);
        setReceipt({ turn: turnKey, text: `${titles[kind]}先を${candidate.name}に決めました` });
        playCue(kind);
      }
      setTarget("");
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "行動の送信に失敗しました");
    } finally {
      setSubmitting(false);
    }
  };

  return <ActionForm action={action} title={titles[kind] + "先"} target={target}
    onSelect={setTarget} submitting={submitting} onSubmit={() => void submit()}
    onSkip={canSkip ? () => void submit(true) : undefined} />;
}
