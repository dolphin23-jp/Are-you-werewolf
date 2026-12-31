import {deathNotice} from "./deathNotice";
import type { GameView } from "../../api/types";
import { displayDay, deathDay } from "./publicDay";
import { Portrait } from "./Portrait";

export function Morning({ view, onInspect, onMessage }: {
  view: GameView; onInspect: (id: string) => void; onMessage: (id: string) => void;
}) {
  const day = displayDay(view);
  const alive = view.players.filter(p => p.alive).length;
  const night = view.players.filter(p => deathDay(p) === day && p.death_cause !== "executed");
  const executed = view.players.find(p => deathDay(p) === day - 1 && p.death_cause === "executed");
  const name = (id: string) => view.players.find(p => p.player_id === id)?.name ?? id;
  const reports = (view.public_result_claims ?? []).filter(c => c.day === day);
  const votes = view.vote_history.filter(v => v.day === day - 1);
  const finalRound = Math.max(0, ...votes.map(v => v.round));
  const tally = votes.filter(v => v.round === finalRound && v.target_id === executed?.player_id);
  const person = (id: string) => <button type="button" className="morning-person" onClick={() => onInspect(id)} key={id}>
    <Portrait playerId={id} />{name(id)} <span aria-hidden="true">›</span>
  </button>;
  if (!day) return null;
  return <section className="morning-log">
    <h3>{day}日目の朝<span>生存 {alive} / {view.players.length}</span></h3>
    {day > 1 && <div><small>昨日の処刑</small>
      {executed ? <>{person(executed.player_id)}{tally.length > 0 && <span>{tally.length}票</span>}</> : "なし"}
    </div>}
    <div><small>朝の犠牲者</small>{night.length ? night.map(p => person(p.player_id)) : "なし"}</div>
    {[...(executed?[executed]:[]),...night].map(p=><p key={p.player_id}>{deathNotice(view,p)}</p>)}
    {day > 1 && <p>昨夜の犠牲者から襲撃と呪殺の区別はできません。</p>}
    {reports.length > 0 && <h3>今日の公開判定</h3>}
    {reports.map((c, i) => {
      const source = view.public_chat.find(m => m.message_id === c.source_message_id);
      const text = (c.result_type === "seer" ? "占い" : "霊媒") + "　" + name(c.claimant_id) + " → " + name(c.target_id);
      return <div key={i}>{source ? <button className="source-link" onClick={() => onMessage(source.message_id)}>{text} ↗</button> : text}
        <strong className={c.is_werewolf ? "dark" : "light"}>{c.is_werewolf ? "● 黒" : "○ 白"}</strong>
      </div>;
    })}
  </section>;
}
