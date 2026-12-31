import { useState } from "react";
import { createGame, startGame } from "../../api/client";
import { useGameStore } from "../../state/gameStore";
import { MoonCrest } from "./MoonCrest";
import "./pagesMode.css";
import "./ceremony.css";

export function WelcomeScreen() {
  const pages = import.meta.env.MODE === "pages";
  const [mode, setMode] = useState<"standard" | "history">(() =>
    pages && new URLSearchParams(window.location.search).get("mode") === "history" ? "history" : "standard",
  );
  const [seed, setSeed] = useState(() =>
    mode === "history" ? new URLSearchParams(window.location.search).get("seed") ?? "" : "",
  );
  const [name, setName] = useState("あなた");
  const [loading, setLoading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const setSession = useGameStore((s) => s.setSession);
  const refreshView = useGameStore((s) => s.refreshView);

  const handleStart = async () => {
    const seedText = mode === "history" ? seed.trim() : "";
    if (seedText && (!/^\d+$/.test(seedText) || Number(seedText) > 2147483647)) {
      setLocalError("シード値は0〜2147483647の整数で入力してください。");
      return;
    }
    setLoading(true);
    setLocalError(null);
    try {
      const humanName = name.trim() || "あなた";
      const created = pages
        ? await createGame(humanName, seedText ? Number(seedText) : undefined, mode)
        : await createGame(humanName);
      await startGame(created.session_id);
      setSession(created.session_id, created.human_player_id, created.player_names);
      await refreshView();
    } catch (e) {
      setLocalError(e instanceof Error ? e.message : "ゲームの開始に失敗しました");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className={"screen screen--welcome ceremony" + (pages ? " pages-welcome" : "")}>
      <div className="ceremony-intro">
        <MoonCrest emblem="werewolf" />
        <h1>Are you werewolf?</h1>
        <p className="lead">AI 16人と挑む、本格チャット人狼。</p>
      </div>
      <form className="ceremony-entry" onSubmit={(e) => {
        e.preventDefault();
        if (!loading) void handleStart();
      }}>
        {pages && (
          <section className="pages-mode">
            <div className="pages-mode__switch" role="group" aria-label="対戦モード">
              {(["standard", "history"] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  aria-pressed={mode === option}
                  disabled={loading}
                  onClick={() => { setMode(option); setLocalError(null); }}
                >
                  {option === "standard" ? "通常対戦" : "検証モック"}
                </button>
              ))}
            </div>
            <p>{mode === "history"
              ? "実戦の会話傾向を取り入れたAIと対戦します。終了後に各AIの推理と投票・夜の行動の理由を確認できます。"
              : "16人のAIがそれぞれの視点で配役を推理し、投票や夜の行動を選びます。"}</p>
            {mode === "history" && (
              <label className="field">
                <span>シード値（任意）</span>
                <input
                  inputMode="numeric"
                  placeholder="同じ値で同じ配役、空欄は抽選"
                  value={seed}
                  disabled={loading}
                  onChange={(event) => { setSeed(event.target.value); setLocalError(null); }}
                />
              </label>
            )}
          </section>
        )}
        <label className="field">
          <span>あなたの名前</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={16}
            disabled={loading}
            placeholder="あなたの名前"
          />
        </label>
        {localError && <p role="alert" className="error-text">{localError}</p>}
        <button className="btn btn--primary" type="submit" disabled={loading}>
          {loading ? (pages ? "ゲームを読み込み中…" : "準備中...") : "ゲームを始める"}
        </button>
        {pages && (
          <p className="pages-mode__notice">
            外部API・生成AIを使わず、無料で遊べます。<br />
            ページを閉じると対戦は終了します。
          </p>
        )}
      </form>
    </div>
  );
}
