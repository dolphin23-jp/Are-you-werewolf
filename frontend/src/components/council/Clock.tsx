import { controlDiscussion } from "../../api/client";
import type { GameView } from "../../api/types";
import { useGameStore } from "../../state/gameStore";

export function Clock({ view: v }: { view: GameView }) {
  const { busy, setBusy, setError, refreshView } = useGameStore();
  if (v.phase !== "discussion") return null;
  const { spoken, total } = v.discussion_progress;
  const done = import.meta.env.MODE === "pages" && total > 0 && spoken >= total;
  async function change(action: "step" | "pause" | "resume") {
    setBusy(true);
    try {
      await controlDiscussion(v.session_id, action);
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "進行を変更できません");
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="round-clock" data-frozen={v.discussion_paused}>
      <button
        type="button"
        disabled={busy || (!v.discussion_paused && done)}
        title="考える間は議論を停止できます"
        onClick={() => void change(v.discussion_paused ? "resume" : "pause")}
      >
        {v.discussion_paused ? "▶ 再開" : done ? "発言終了" : "Ⅱ 停止"}
      </button>
      {v.discussion_paused && (
        <button type="button" disabled={busy || done} onClick={() => void change("step")}>
          1発言 ›
        </button>
      )}
    </div>
  );
}
