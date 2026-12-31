import {Clock} from "./Clock";
import { useState } from "react";
import { type GameView, ROLE_LABELS } from "../../api/types";
import { crew, actionName, recordTime, type Intel, type TableRecord } from "./intelRecords";
import "./tableIntel.css";

export function Lock() {
  return <svg width="13" height="15" viewBox="0 0 16 18" fill="none" stroke="currentColor"
    strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
    <rect x="2" y="7" width="12" height="9" rx="2" /><path d="M5 7V5a3 3 0 1 1 6 0v2M8 11v1.5"/>
  </svg>;
}

export function Outcome({ row }: { row: TableRecord }) {
  return <b className="intel-outcome" data-kind={row.kind} data-black={row.black}>
    {row.black === undefined ? actionName[row.kind] : row.black ? "黒" : "白"}
  </b>;
}

interface RecordProps {
  view: GameView;
  intel: Intel;
  onInspect: (id: string) => void;
}

export function TableRibbon({ view, intel, onInspect, onOpen, onMap, onStrategy, onQuestion }: RecordProps & { onMap:()=>void; onOpen: () => void; onStrategy: () => void; onQuestion: (id:string) => void }) {
  const { personal, reports, name, describe } = intel;
  const me = view.your_player_id;
  const group = view.your_role === "werewolf" || view.your_role === "freemason";
  const newest = personal.filter(r => r.night === personal[0]?.night);
  const rows = [...newest, ...reports, ...personal.slice(newest.length)];
  return <div className="intel-bar" aria-label="円卓の記録" role="group">
    <Clock view={view}/>
    <button type="button" className="map-open" aria-haspopup="dialog" onClick={onMap}>推理盤</button>
    <button className="intel-open" type="button" onClick={onOpen} aria-label="円卓の記録を開く" aria-haspopup="dialog">
      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6"
        strokeLinejoin="round" aria-hidden="true">
        <path d="M2 12Q12-2 22 12Q12 26 2 12Z"/><circle cx="12" cy="12" r="3.8" />
        <path d="M12 1v3m0 16v3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2"/>
      </svg>
      円卓の記録<span>›</span>
    </button>
    {group && view.counsel && <button type="button" onClick={onStrategy} className="strategy-open"
      aria-label="仲間の作戦ボード" aria-haspopup="dialog"><Lock />{view.phase === "dawn" ? "作戦結果" : "作戦"}</button>}
    <div className="intel-scroll" key={view.session_id + ":" + view.phase + ":" + rows.length}>
      {view.outgoing_questions?.map(q => <button key={q.source} type="button" className="question-wait"
        onClick={() => onQuestion(q.source)}>{name(q.target)} 返信待ち</button>)}
      {group && <div className="intel-allies" data-wolf={view.your_role === "werewolf"}>
        <Lock />{view.your_role === "werewolf" ? "仲間" : "相方"}
        {view.allies.map(id => <button type="button" key={id} onClick={() => onInspect(id)}
          data-dead={!view.players.find(p => p.player_id === id)?.alive}>
          {crew(view, id) === "アルファ" && "α "}{name(id)}
        </button>)}
      </div>}
      {rows.map((r, i) => <button className="intel-chip" type="button" key={i} onClick={() => onInspect(r.target)}
        data-private={r.reported == null} title={describe(r)} aria-label={describe(r)}>
        {r.reported == null && <Lock />}
        <small>{recordTime(r, true)}</small>
        {r.reported != null ? <>{name(r.actor)}<em>{r.kind === "seer" ? "占" : "霊"}</em></>
          : r.black != null ? actionName[r.kind] : r.kind === "proposal" ? name(r.actor) : null}
        {(r.black != null || r.kind === "proposal") && <span>→</span>}
        {name(r.target)}<Outcome row={r} />
      </button>)}
      {!group && !rows.length && <span className="intel-empty">{view.your_role && ROLE_LABELS[view.your_role]}
        <span> · </span>{view.phase === "night" ? "ここに判定や夜の記録が残ります" : "まだ判定の申告はありません"}</span>}
      {group && crew(view, me) === "アルファ" && <span className="intel-empty">あなたがアルファ</span>}
    </div>
  </div>;
}

export function SeatIntel({ id, intel }: { id: string; intel: Intel }) {
  const reports = intel.reports.filter(r => r.target === id);
  const mine = intel.personal.filter(r => r.target === id);
  const r = mine[0];
  const report = reports[0];
  const split = reports.some(c => reports.some(other => c.kind === other.kind && c.black !== other.black));
  return <>
    {report && <span className="seat-report" data-split={split} data-black={report.black} aria-hidden="true">
      {intel.key(report.actor)}{report.night == null ? report.reported + "日" : report.night || "初"}
      {split ? "割" : report.black ? "黒" : "白"}{!split && reports.length > 1 && "⁺"}
    </span>}
    {r && <span className="seat-private" data-kind={r.kind} data-black={r.black} aria-hidden="true">
      {r.kind === "proposal" ? (r.actor === intel.me ? "自案" : r.actor === intel.alpha ? "α案" : "候補") : r.kind === "attack" ? "襲" + r.night :
        r.kind === "guard" ? "護" + r.night : (r.kind === "seer" ? "占" : "霊") + (r.black ? "黒" : "白")}
    </span>}
  </>;
}

export function TableRecords({ view, intel, onInspect, onMessage }: RecordProps & { onMessage: (id: string) => void }) {
  const { personal, reports, name, reporters } = intel;
  const [selected, setSelected] = useState("");
  const author = reporters.includes(selected) ? selected : "";
  const wolf = view.your_role === "werewolf";
  const list = (rows: TableRecord[]) => <ol className="intel-list">
    {rows.map((r, i) => <li key={i}>
      <small>{recordTime(r)}{r.night != null && r.reported != null && " · " + r.reported + "日目に報告"}</small>
      <div>
        <button type="button" onClick={() => onInspect(r.actor)}>{name(r.actor)}</button>
        {r.black != null && <em>{actionName[r.kind]}</em>}<span>→</span>
        <button type="button" onClick={() => onInspect(r.target)}>{name(r.target)}</button>
        <Outcome row={r} />
        {r.source && <button type="button" className="intel-source" onClick={() => onMessage(r.source!)}>発言へ ↗</button>}
      </div>
    </li>)}
  </ol>;
  return <div className="intel-ledger">
    {view.your_role && <h3><Lock />{ROLE_LABELS[view.your_role]} · {wolf ? "人狼限定" : "自分の記録"}</h3>}
    {(wolf || view.your_role === "freemason") && <p>
      {wolf ? "仲間" : "相方"}&#x3000;{view.allies.map(id => name(id) +
        (view.players.find(p => p.player_id === id)?.alive ? "" : "（死亡）")).join("、")}
      {wolf && view.alpha_wolf_id && "　α " + name(view.alpha_wolf_id)}
    </p>}
    {personal.length > 0 && list(personal)}
    {wolf && <p>「自案」「α案」「候補」は自分・アルファ・他の仲間の提案です。「襲」は実際の襲撃先を示し、成否はわかりません。</p>}
    <h3>公開された占い・霊媒の申告</h3>
    {!reports.length ? <p>まだ判定の申告はありません。</p> : <>
      <p>顔の印は報告者の略称・対象の夜または処刑日・判定の順です。「初」は初夜です。対象日が不明なときは報告日を「日」で表示します。割は判定の不一致、⁺ は複数の報告を示します。</p>
      <div className="intel-tabs">
        <button type="button" aria-pressed={!author} onClick={() => setSelected("")}>全員</button>
        {reporters.map(id => <button type="button" key={id} aria-pressed={author === id}
          onClick={() => setSelected(id)}><b>{intel.key(id)}</b> {name(id)}</button>)}
      </div>
      {list(reports.filter(r => !author || r.actor === author))}
    </>}
    <p>白は「人狼ではない」という判定です。公開申告には嘘が含まれることがあります。</p>
  </div>;
}
