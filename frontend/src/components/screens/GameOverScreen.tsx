import { RolePanel } from "../panels/RolePanel";
import { Sheet } from "../council/Sheet";
import { Replay } from "./Replay";
import { deathLabel } from "../council/records";
import { ROLE_LABELS, type DebugView, type GameView } from "../../api/types";
import { downloadTranscript, getDebugView } from "../../api/client";
import { useGameStore } from "../../state/gameStore";
import { useState } from "react";
import { MoonCrest } from "./MoonCrest";
import "./pagesMode.css";
import "./ceremony.css";

const WINNER_LABELS: Record<string, string> = {
  village: "村人陣営の勝利",
  werewolf: "人狼陣営の勝利",
  fox: "妖狐陣営の勝利",
};

const ACTION_LABELS = { vote: "投票", divine: "占い", guard: "護衛", attack: "襲撃" };

function DecisionReview({ view }: { view: GameView }) {
  const [items, setItems] = useState<DebugView["mock_decisions"]>();
  const [day, setDay] = useState(0);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const names = Object.fromEntries(view.players.map((p) => [p.player_id, p.name]));
  const days = [...new Set(items?.map((item) => item.day))].sort((a, b) => a - b);

  const toggle = async () => {
    if (items) {
      setOpen(!open);
      return;
    }
    setFailed(false);
    setLoading(true);
    try {
      const { mock_decisions = [] } = await getDebugView(view.session_id);
      setItems(mock_decisions);
      setDay(mock_decisions.at(-1)?.day ?? 0);
      setOpen(true);
    } catch {
      setFailed(true);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="pages-review">
      <p>
        検証モック · シード値 <strong>{view.mock_seed}</strong>
        <a href={`?mode=history&seed=${view.mock_seed}`}>同じ配役で試す</a>
      </p>
      <button className="btn" disabled={loading} aria-expanded={open} onClick={() => void toggle()}>
        {loading ? "読み込み中…" : open ? "行動の理由を隠す" : "投票・夜の行動の理由を見る"}
      </button>
      {failed && <p role="alert">行動の記録を取得できませんでした。もう一度お試しください。</p>}
      {open && (days.length ? (
        <>
          <label>
            振り返る日
            <select value={day} onChange={(event) => setDay(Number(event.target.value))}>
              {days.map((d) => <option key={d} value={d}>{d === 0 ? "最初の夜" : `${d}日目`}</option>)}
            </select>
          </label>
          <ul key={day} aria-label="AIの行動記録" tabIndex={0}>
            {items?.filter((item) => item.day === day).map((item, i) => (
              <li key={i}>
                <strong>
                  {ACTION_LABELS[item.action]}
                  {item.action === "vote" && item.round > 1 && `（${item.round}回目）`}
                </strong>
                {names[item.actor] ?? item.actor} → {names[item.target] ?? item.target}
                {item.inference && <p>{item.inference}</p>}
                {item.action === "vote" && item.judgment ? (
                  <dl>
                    <dt>支持材料</dt><dd>{item.support || "なし"}</dd>
                    <dt>反対材料</dt><dd>{item.opposition || "なし"}</dd>
                    <dt>最終判断</dt><dd>{item.judgment}</dd>
                  </dl>
                ) : <p>{item.reason}</p>}
              </li>
            ))}
          </ul>
        </>
      ) : <p>この対戦には行動の記録がありません。</p>)}
    </section>
  );
}

export function GameOverScreen() {
  const view = useGameStore((s) => s.view);
  const debug = useGameStore((s) => s.debug);
  const debugMode = useGameStore((s) => s.debugMode);
  const toggleDebug = useGameStore((s) => s.toggleDebug);
  const refreshDebug = useGameStore((s) => s.refreshDebug);
  const reset = useGameStore((s) => s.reset);
  const sessionId = useGameStore((s) => s.sessionId);
  const setError = useGameStore((s) => s.setError);
  const [showRecords, setShowRecords] = useState(false);
  const [downloading, setDownloading] = useState(false);

  if (view?.phase !== "game_over") return null;

  const faction = view.is_draw || !view.winner ? "draw" : view.winner;
  const emblem = faction === "village" ? "villager" : faction;

  const resultLabel = view.is_draw
    ? "引き分け"
    : (view.winner && WINNER_LABELS[view.winner]) || "終了";

  const handleShowRoles = () => {
    toggleDebug();
    void refreshDebug();
  };

  const handleDownloadTranscript = async () => {
    if (!sessionId) return;
    setDownloading(true);
    try {
      await downloadTranscript(sessionId);
    } catch (e) {
      setError(e instanceof Error ? e.message : "解析用ログの取得に失敗しました");
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="screen screen--game-over ceremony" data-faction={faction}>
      <div className="ceremony-ending">
        <MoonCrest emblem={emblem} />
        <h1>{resultLabel}</h1>
        <p className="lead">{view.victory_reason}</p>
      </div>
      <Replay key={view.session_id} view={view} />

      {view.your_role && <button type="button" className="btn" aria-haspopup="dialog"
        onClick={() => setShowRecords(true)}>自分の夜の記録・推理メモ</button>}
      {showRecords && <Sheet title="自分の夜の記録" onDismiss={() => setShowRecords(false)}>
        <RolePanel />
      </Sheet>}

      {view.mock_mode === "history" && <DecisionReview view={view} />}

      <button className="btn" aria-expanded={debugMode} onClick={handleShowRoles}>
        {debugMode ? "役職一覧を隠す" : "全員の役職を見る"}
      </button>

      {debugMode && debug?.phase === "game_over" && debug.session_id === view.session_id && (
        <ul className="role-reveal-list">
          {debug.players.map((p) => (
            <li key={p.player_id}>
              <strong>{p.name}</strong><span>{ROLE_LABELS[p.role]}</span>
              {!p.alive && <small>{deathLabel(p, true)}</small>}
            </li>
          ))}
        </ul>
      )}

      <button className="btn" disabled={downloading} onClick={() => void handleDownloadTranscript()}>
        {downloading ? "ログを準備中..." : "解析用ログをダウンロード"}
      </button>

      <button className="btn btn--primary" onClick={reset}>
        もう一度遊ぶ
      </button>
    </div>
  );
}
