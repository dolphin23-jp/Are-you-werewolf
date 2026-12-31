import { useState } from "react";
import { sendChat } from "../../api/client";
import { ROLE_LABELS } from "../../api/types";
import { useGameStore } from "../../state/gameStore";

export function COPanel({ onMessage }: { onMessage: (id: string) => void }) {
  const view = useGameStore((s) => s.view);
  const playerNames = useGameStore((s) => s.playerNames);

  const refresh = useGameStore((s) => s.refreshView);
  const [pending, setPending] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  if (!view) return null;

  const canRetract = view.mock_mode === "history" && view.phase === "discussion" &&
    view.players.some((p) => p.player_id === view.your_player_id && p.alive);
  const retract = (content: string, label: string) => canRetract &&
    <button type="button" className="source-link" disabled={busy} aria-label={label}
      onClick={() => { setPending(content); setError(false); }}>撤回</button>;
  const publish = async () => {
    setBusy(true);
    try {
      await sendChat(view.session_id, pending);
      setPending("");
      await refresh();
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  };

  const link = (id?: string) => id && view.public_chat.some((m) => m.message_id === id) &&
    <button type="button" className="source-link" onClick={() => onMessage(id)}>発言へ ↗</button>;

  return (
    <div className="panel co-panel">
      <h3>公開情報まとめ</h3>
      <p className="co-panel__hint">議論中に本人が明かしたCOを自動で記録します</p>
      {canRetract && pending && (
        <div className="claim-confirm">
          <p>「{pending}」と全体に発言します。</p>
          {pending === "COを撤回します。" && <p>自分が出した判定もすべて撤回します。</p>}
          <button type="button" className="btn" disabled={busy} onClick={() => setPending("")}>戻る</button>
          <button type="button" className="btn btn--primary" disabled={busy} onClick={() => void publish()}>撤回を発言</button>
          {error && <p role="alert">送信できませんでした。もう一度お試しください。</p>}
        </div>
      )}
      {canRetract && view.mock_proposal && (
        <p>自分の吊り提案 → {playerNames[view.mock_proposal]} {retract("吊り先を撤回します。", "吊り提案を撤回")}</p>
      )}
      {view.co_declarations.length > 0 ? (
        <ul>
          {view.co_declarations.map((c, i) => (
            <li key={i}>
              {playerNames[c.player_id] ?? c.player_id}: {ROLE_LABELS[c.claimed_role]}CO {link(c.source_message_id)}
              {c.player_id === view.your_player_id && retract("COを撤回します。", "自分のCOを撤回")}
            </li>
          ))}
        </ul>
      ) : (
        <p className="co-panel__empty">まだ誰もCOしていません</p>
      )}
      {(view.public_result_claims ?? []).length > 0 && (
        <section className="public-results">
          <h4>公開された判定</h4>
          <ul>
            {(view.public_result_claims ?? []).map((claim, index) => (
              <li key={`${claim.claimant_id}-${claim.target_id}-${claim.day}-${index}`}>
                {claim.day}日目 {playerNames[claim.claimant_id] ?? claim.claimant_id}（{claim.result_type === "seer" ? "占い" : "霊媒"}）→ {playerNames[claim.target_id] ?? claim.target_id}：{claim.is_werewolf ? "黒" : "白"} {link(claim.source_message_id)}
                {claim.claimant_id === view.your_player_id && retract(
                  `${playerNames[claim.target_id]}の判定を撤回します。`, `${playerNames[claim.target_id]}の判定を撤回`,
                )}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
