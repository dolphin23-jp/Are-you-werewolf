import { Reader } from "./Reader";
import { useEffect, useMemo, useRef, useState } from "react";
import { playCue } from "../../sound/audio";
import { getDebugView } from "../../api/client";
import { ROLE_LABELS, type DebugView, type GameView } from "../../api/types";
import { Portrait } from "../council/Portrait";
import { Sheet } from "../council/Sheet";
import { deathLabel } from "../council/records";
import { replayFrames } from "./replayFrames";
import "./replay.css";

function Playback({ game }: { game: DebugView }) {
  const frames = useMemo(() => replayFrames(game), [game]);
  const [step, setStep] = useState(0);
  const [auto, setAuto] = useState(false);
  const [speed, setSpeed] = useState(2400);
  const content = useRef<HTMLDivElement>(null);
  const frame = frames[step];
  const previous = useRef(step);
  useEffect(() => {
    if (previous.current === step) return;
    previous.current = step;
    if (auto) playCue(frame.deaths?.length ? "verdict" : frame.speaker ? "speak" : "page");
  }, [auto, frame, step]);
  const end = step === frames.length - 1;
  const chapters = [...new Set(frames.map(f => f.chapter))];
  const dead = new Set(frames.slice(0, step + 1).flatMap(f => f.deaths ?? []));
  function seek(index: number) {
    setAuto(false);
    setStep(index);
  }
  useEffect(() => {
    if (content.current) content.current.scrollTop = 0;
    if (!auto || end) return;
    const timer = window.setTimeout(() => setStep(step + 1), speed);
    return () => window.clearTimeout(timer);
  }, [step, speed, auto, end]);
  return <div className="replay">
    <div className="replay-bar">
      <select aria-label="再生する場面" value={frame.chapter}
        onChange={e => seek(frames.findIndex(f => f.chapter === e.target.value))}>
        {chapters.map(c => <option key={c}>{c}</option>)}
      </select>
      <select aria-label="再生速度" value={speed} onChange={e => setSpeed(Number(e.target.value))}>
        <option value={4800}>0.5倍</option>
        <option value={2400}>1倍</option>
        <option value={1200}>2倍</option>
        <option value={600}>4倍</option>
      </select>
      <small>{step + 1} / {frames.length}</small>
    </div>
    <div className="replay-frame" ref={content} tabIndex={0} aria-live={auto ? "off" : "polite"}>
      <h3>{frame.speaker && <Portrait playerId={frame.speaker} />}{frame.title}</h3>
      {frame.lines.map((text, i) => <p key={i}>{text}</p>)}
    </div>
    <input aria-label="再生位置" type="range" min="0" max={frames.length - 1} value={step}
      onChange={e => seek(Number(e.target.value))} />
    <div className="replay-bar">
      <button type="button" className="btn" disabled={!step} onClick={() => seek(step - 1)}>‹ 前へ</button>
      <button type="button" className="btn btn--primary" onClick={() => {
        if (end) setStep(0);
        setAuto(end || !auto);
      }}>{end ? "最初から再生" : auto ? "一時停止" : "自動再生"}</button>
      <button type="button" className="btn" disabled={end} onClick={() => seek(step + 1)}>次へ ›</button>
    </div>
    <h3>全員の役職 <small>この時点で生存 {game.players.length - dead.size}人</small></h3>
    <div className="replay-cast">
      {game.players.map(p => <div key={p.player_id} data-dead={dead.has(p.player_id)}>
        <Portrait playerId={p.player_id} />
        <div><b>{p.name}</b><span>{ROLE_LABELS[p.role]}</span>
          {dead.has(p.player_id) && <small>{deathLabel(p, true)}</small>}</div>
      </div>)}
    </div>
  </div>;
}

export function Replay({ view }: { view: GameView }) {
  const [game, setGame] = useState<DebugView>();
  const [reading,setReading] = useState(false);
  const [open, setOpen] = useState(false);
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(false);
  if (view.phase !== "game_over") return null;

  async function start(read=false) {
    setReading(read);
    if (game) {
      setOpen(true);
      return;
    }
    setLoading(true);
    setFailed(false);
    try {
      const result = await getDebugView(view.session_id);
      if (result.phase !== "game_over" || result.session_id !== view.session_id) {
        setFailed(true);
        return;
      }
      setGame(result);
      setOpen(true);
    } catch {
      setFailed(true);
    } finally {
      setLoading(false);
    }
  }

  return <>
    <button className="btn replay-open" disabled={loading} onClick={() => void start()}>
      {loading ? "記録を読込中…" : "▶ 試合をリプレイ"}
    </button>
    <button className="btn replay-open" disabled={loading} onClick={()=>void start(true)}>対戦ログを読む</button>
    {failed && <p role="alert">試合記録を取得できません。もう一度お試しください。</p>}
    {open && game && <Sheet title={reading?"対戦ログ":"試合リプレイ"} onDismiss={() => setOpen(false)}>
      {reading ? <Reader game={game} me={view.your_player_id}/> : <Playback game={game} />}
    </Sheet>}
  </>;
}
