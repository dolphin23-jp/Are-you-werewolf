import {deathNotice} from "../council/deathNotice";
import {Board,type Snapshot} from "../council/Map";
import {noteKey,readNote} from "../council/records";
import type {Layer} from "../council/mapData";
import "../council/map.css";
import { useLayoutEffect, useEffect, useState } from "react";
import { endDiscussion, startDiscussion, startNight } from "../../api/client";
import { PHASE_LABELS, type GameView } from "../../api/types";
import { SoundButton } from "../../sound/GameSound";
import { AiBudgetNotice } from "../common/AiBudgetNotice";
import { PhaseEffects, PhaseSeal } from "../council/PhaseEffects";
import { Morning } from "../council/Morning";
import { Relationships } from "../council/Relationships";
import { displayDay as dayNumber } from "../council/publicDay";
import { actionName, tableIntel } from "../council/intelRecords";
import { Lock, Outcome, TableRibbon, TableRecords } from "../council/TableIntel";
import { Strategy } from "../council/Strategy";
import { RoundTable } from "../council/RoundTable";
import { PlayerDetails } from "../council/PlayerDetails";
import { Sheet } from "../council/Sheet";
import { RolePanel } from "../panels/RolePanel";
import { ChatPanel } from "../panels/ChatPanel";
import { NightActionPanel } from "../panels/NightActionPanel";
import { VotePanel } from "../panels/VotePanel";
import { COPanel } from "../panels/COPanel";
import { DebugPanel } from "../panels/DebugPanel";
import { GameOverScreen } from "./GameOverScreen";
import { useGameStore } from "../../state/gameStore";

type Overlay = "map" | "strategy" | "intel" | "tally" | "morning" | "role" | "advance" | { player: string };

function announcement(view: GameView) {
  const morning = view.phase === "dawn";
  const names = view.players.filter((p) => !p.alive && (morning
    ? p.death_day === view.day && p.death_cause !== "executed"
    : p.death_day === view.day && p.death_cause === "executed"))
    .map((p) => deathNotice(view,p)).join("。\n");
  return names || (morning ? "昨夜の犠牲者はいません" : "処刑された人はいません");
}

function VoteBreakdown({ view }: { view: GameView }) {
  const names = new Map(view.players.map((p) => [p.player_id, p.name]));
  const votes = view.vote_history.filter((v) => v.day === view.day);
  return <>
    {[...new Set(votes.map((v) => v.round))].reverse().map((round) => {
      const counts = new Map<string, string[]>();
      for (const vote of votes.filter((v) => v.round === round)) {
        const voters = counts.get(vote.target_id) ?? [];
        voters.push(names.get(vote.voter_id) ?? vote.voter_id);
        counts.set(vote.target_id, voters);
      }
      return <section className="tally-round" key={round}>
        <h3>{round === 1 ? "初回投票" : `決選投票（${round}回目）`}</h3>
        {[...counts.entries()].sort((a, b) => b[1].length - a[1].length).map(([id, voters]) =>
          <p key={id}><strong>{names.get(id)}&#x3000;{voters.length}票</strong><br />{voters.join("、")}</p>)}
      </section>;
    })}
  </>;
}

function Icon({ book = false }: { book?: boolean }) {
  return <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor"
    strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true">
    {book ? <path d="M12 6Q8 3 2 4V19Q8 18 12 21Q16 18 22 19V4Q16 3 12 6V21" />
      : <path d="M11 2a10 10 0 1 0 11 12A9 9 0 0 1 11 2ZM18 1v7m-3.5-3.5h7"/>}
  </svg>;
}

export function MainGameScreen() {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const connected = useGameStore((s) => s.connected);
  const error = useGameStore((s) => s.error);
  const busy = useGameStore((s) => s.busy);
  const setBusy = useGameStore((s) => s.setBusy);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const setSpeaker = useGameStore((s) => s.setSelectedSpeakerId);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [journal, setJournal] = useState(() =>
    typeof window.matchMedia === "function" && window.matchMedia("(min-width: 1050px) and (min-height: 600px)").matches);
  const [largeBook, setLargeBook] = useState(false);
  const [marks, setMarks] = useState<Record<string, string>>({});
  const [map,setMap]=useState<{layer:Layer;id?:string}>({layer:"投票"});
  const [entries,save]=useState<Snapshot[]>([]);
  useLayoutEffect(()=>{
    if(!view || view.phase==="game_over")return;
    const title=(dayNumber(view)?dayNumber(view)+"日目 ":"初夜 ")+PHASE_LABELS[view.phase]+(view.phase==="runoff"?" "+view.vote_round:"");
    const row={view,title,marks:Object.fromEntries(view.players.map(p=>{
      const key=noteKey(view,p.player_id);
      return [key,marks[key]??readNote(key).mark];
    }))};
    save(old=>{
      const last=old.at(-1);
      if(last?.view.session_id!==view.session_id)return [row];
      return [...(last.title===title?old.slice(0,-1):old),row];
    });
  },[view,marks]);
  function showMap(layer:Layer,id?:string){setMap({layer,id});setOverlay("map");}
  const [focusMessage, setFocusMessage] = useState<{ id: string }>();
  const [privateRequest, setPrivateRequest] = useState<{ turn: string; target?: string }>();
  const [selection, setSelection] = useState<{ id: string; turn: string }>();
  const turn = [sessionId, view?.day, view?.phase, view?.vote_round].join(":");

  useEffect(() => {
    setOverlay(null);
    setExpanded(false);
    setLargeBook(false);
    if (typeof window.matchMedia === "function" &&
        window.matchMedia("(max-width: 989px), (max-height: 569px)").matches) setJournal(false);
  }, [turn]);

  if (!view || !sessionId) {
    return <div className="screen"><p>ゲーム情報を読み込んでいます...</p></div>;
  }
  if (view.phase === "game_over") return <GameOverScreen />;

  const runAction = async (action: (id: string) => Promise<void>) => {
    setBusy(true);
    setOverlay(null);
    try {
      await action(sessionId);
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "操作に失敗しました");
    } finally {
      setBusy(false);
    }
  };
  const openPrivate = (target?: string) => {
    if (window.matchMedia?.("(max-width: 989px), (max-height: 569px)").matches) setJournal(false);
    setOverlay(null);
    setFocusMessage(undefined);
    setSpeaker(null);
    setPrivateRequest({ turn, target });
    setExpanded(true);
  };
  const inspect = (player: string) => setOverlay({ player });
  const openMessage = (id: string) => {
    setOverlay(null);
    setPrivateRequest(undefined);
    setFocusMessage({ id });
    setExpanded(true);
  };
  const selected = selection?.turn === turn ? selection : undefined;
  const intel = tableIntel(view);
  const alive = view.players.filter((p) => p.alive).length;
  const { phase, day } = view;
  const spectating = import.meta.env.MODE === "pages" &&
    view.players.some((p) => p.player_id === view.your_player_id && !p.alive);
  const displayDay = dayNumber(view);
  const result = phase === "dawn" && intel.personal.find(r => r.night === day && r.kind !== "proposal");
  const morning = <Morning view={view} onInspect={inspect} onMessage={openMessage} />;

  return (
    <main className="council" data-phase={phase} data-frozen={view.discussion_paused} data-journal={journal} data-large-book={largeBook} onPointerMove={(event) => {
      if (event.pointerType !== "mouse") return;
      const style = event.currentTarget.style;
      style.setProperty("--pan-x", `${(0.5 - event.clientX / window.innerWidth) * 18}px`);
      style.setProperty("--pan-y", `${(0.5 - event.clientY / window.innerHeight) * 10}px`);
    }} onKeyDown={(event) => {
      if (event.key === "Escape" && !overlay) {
        if (expanded) setExpanded(false);
        else setJournal(false);
      }
    }}>
      <div className="hall-art" aria-hidden="true" />
      <PhaseEffects view={view} />
      <div className="council-heading">
        <header className="council-top">
          <div className="top-group">
            <button type="button" className="tool" onClick={() => setOverlay("role")}><Icon />夜の記録</button>
            <button type="button" className="tool" aria-expanded={journal} aria-controls="handbook" onClick={() => { setJournal(!journal); setLargeBook(false); }}><Icon book />手帳</button>
          </div>
          <div className="phase-info">
            <h1>{displayDay === 0 ? "初夜" : <>{displayDay}日目<span>✦</span>{view.discussion_paused?"停止中":PHASE_LABELS[phase]}</>}</h1>
            <div>
              <span className={`connection-dot connection-dot--${connected ? "on" : "off"}`}
                title={connected ? "接続中" : "再接続中"} /> 生存 {alive} / {view.players.length}
            </div>
          </div>
          <div className="top-group">
            <SoundButton />
            {phase === "discussion" && <button type="button" className="tool advance" disabled={busy}
              onClick={() => spectating ? void runAction(endDiscussion) : setOverlay("advance")}
              title={spectating ? "残りのAI発言をすべて処理して投票結果まで進めます" : undefined}>
              {spectating ? "早送り" : <>投票へ<span>進む</span></>} ›
            </button>}
          </div>
        </header>
        <TableRibbon onMap={()=>showMap(view.vote_history.length?"投票":"履歴")} onStrategy={() => setOverlay("strategy")} onQuestion={openMessage} view={view} intel={intel} onInspect={inspect} onOpen={() => setOverlay("intel")} />
      </div>
      <div className="council-alerts">
        <AiBudgetNotice exhausted={view.ai_budget_exhausted} costUsd={view.ai_cost_usd} />
        {error && <p className="error-text" role="alert">{error}</p>}
      </div>
      <RoundTable onMark={id=>showMap("推理",id)} intel={intel} localMarks={marks} key={turn} view={view} onInspect={inspect} onMessage={openMessage}>
        <NightActionPanel selection={selected} onOpenPrivate={() => openPrivate()}
          onOpenRecords={() => setOverlay("role")} />
        <VotePanel selection={selected} />
        {(phase === "dawn" || phase === "vote_result") &&
          <div className="phase-announcement">
            <PhaseSeal phase={phase} />
            <p className="death-announcement" role="status" tabIndex={0}>{announcement(view)}</p>
            {result && <button type="button" className="personal-result" aria-label={intel.describe(result)}
              onClick={() => inspect(result.target)}>
              <Lock />
              {result.black != null && <span>{actionName[result.kind]}</span>}
              <strong>{intel.name(result.target)}</strong>
              <Outcome row={result} /> ›
            </button>}
            <button className="btn btn--primary" disabled={busy}
              onClick={() => void runAction(phase === "dawn" ? startDiscussion : startNight)}>
              {busy ? "進行中…" : phase === "dawn" ? "議論を始める" : "夜へ進む"}
            </button>
            {phase === "dawn" && <button type="button" className="tally-link"
              onClick={() => setOverlay("morning")}>朝のまとめ・夜の記録</button>}
            {phase === "vote_result" && <button type="button" className="tally-link"
              onClick={() => { setOverlay("tally"); }}>投票の内訳を見る</button>}
            {phase==="vote_result"&&<button type="button" className="tally-link" onClick={()=>showMap("投票")}>投票の矢印を見る ›</button>}
          </div>}
        {phase === "discussion" && <p className="waiting-text">発言を待っています…</p>}
      </RoundTable>
      {journal && <aside id="handbook" className="handbook" aria-label="推理手帳">
        <div className="handbook-head">
          <h2><Icon book />推理手帳</h2>
          <button type="button" className="resize-book" aria-pressed={largeBook}
            onClick={() => setLargeBook(open => !open)}>{largeBook ? "縮小" : "拡大"}</button>
          {displayDay > 0 && <button type="button" onClick={() => setOverlay("morning")}>朝のまとめ</button>}
          <button type="button" aria-label="手帳を閉じる" onClick={() => setJournal(false)}>×</button>
        </div>
        <div className="handbook-body">
          <COPanel onMessage={openMessage} onInspect={inspect} relationships={
            <Relationships view={view} onInspect={inspect} onMessage={openMessage} />
          } />
          {import.meta.env.DEV && <details className="spectator"><summary>観戦・デバッグ（ネタバレあり）</summary><DebugPanel /></details>}
        </div>
      </aside>}
      {expanded && <div className="chat-shade" onClick={() => setExpanded(false)} />}
      <div className="chat-anchor">
        <ChatPanel expanded={expanded} onExpand={setExpanded} privateRequest={privateRequest?.turn === turn ? privateRequest : undefined}
          focusMessage={focusMessage} onInspect={inspect} />
      </div>
      {overlay && <Sheet key={typeof overlay === "string" ? overlay : overlay.player} title={
        overlay === "map" ? "円卓の推理盤" : overlay === "strategy" ? "仲間の作戦ボード" : overlay === "intel" ? "円卓の記録" : overlay === "tally" ? `${day}日目の投票結果` :
        overlay === "morning" ? "朝のまとめ" : overlay === "role" ? "あなたの役職・夜の記録" :
          overlay === "advance" ? "議論を終了しますか？" : "参加者の記録"
      } onDismiss={() => setOverlay(null)}>
        {overlay==="map"&&entries.length>0&&<Board entries={entries} initial={map.layer} selected={map.id}
          mark={(id,mark)=>{
            const key=noteKey(view,id);
            try{sessionStorage.setItem(key,JSON.stringify({...readNote(key),mark}));}
            catch{setError("印を保存できませんでした");}
            setMarks(old=>({...old,[key]:mark}));
          }} inspect={inspect} message={openMessage}/>}
        {overlay === "strategy" && <Strategy view={view} onChat={() => openPrivate()} />}
        {overlay === "intel" && <TableRecords view={view} intel={intel} onInspect={inspect} onMessage={openMessage} />}
        {overlay === "tally" && <VoteBreakdown view={view} />}
        {overlay === "role" && <RolePanel />}
        {overlay === "morning" && <>
          {morning}
          <button type="button" className="btn personal-night" onClick={() => setOverlay("role")}>自分の夜の記録を見る ›</button>
        </>}
        {overlay === "advance" && phase === "discussion" && <>
          <p>投票に進むと、今日の議論には戻れません。</p>
          {view.pending_questions.length > 0 && <p>未回答の質問が {view.pending_questions.length} 件あります。</p>}
          {!!view.outgoing_questions?.length && <p>仲間を含む参加者からの返信を{view.outgoing_questions.length}件待っています。投票に進むと返信は届きません。</p>}
          <div className="advance-actions">
            <button className="btn" onClick={() => setOverlay(null)}>議論に戻る</button>
            <button className="btn btn--primary" disabled={busy} onClick={() => void runAction(endDiscussion)}>投票へ進む</button>
          </div>
        </>}
        {typeof overlay === "object" && <PlayerDetails playerId={overlay.player} onPropose={openPrivate} onMessage={openMessage} onMark={(key, mark) => setMarks(old => ({ ...old, [key]: mark }))} onFilter={(id) => {
          setSpeaker(id);
          setExpanded(true);
          setOverlay(null);
        }} onTarget={(id) => {
          setSelection({ id, turn });
          setExpanded(false);
          setOverlay(null);
        }} />}
      </Sheet>}
    </main>
  );
}
