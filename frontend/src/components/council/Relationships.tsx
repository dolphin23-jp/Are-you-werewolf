import { useMemo, useState } from "react";
import type { GameView } from "../../api/types";
import { Portrait } from "./Portrait";
import { publicLinks } from "./relationships";
import "./relationships.css";

export function Relationships({ view, onInspect, onMessage }: {
  view: GameView; onInspect: (id: string) => void; onMessage: (id: string) => void;
}) {
  const [focus, setFocus] = useState("");
  const [day, setDay] = useState(0);
  const [type, setType] = useState("すべて");
  const links = useMemo(() => publicLinks(view), [view]);
  const days = [...new Set(links.map(link => link.day))];
  const visible = links.filter(link =>
    (!focus || link.from === focus || link.to === focus) && (!day || day === link.day) &&
    (type === "すべて" || (type === "投票" ? link.kind === "投票" :
      type === "判定" ? link.kind.endsWith("申告") : !link.kind.endsWith("申告") && link.kind !== "投票")));
  const node = (id: string) => <button type="button" className="relation-person" data-focus={id === focus} onClick={() => onInspect(id)}>
    <Portrait playerId={id} /><span>{view.players.find(p => p.player_id === id)?.name ?? id}</span>
  </button>;
  return <section className="relations">
    <div className="relation-filters">
      <select aria-label="相関図の人物" value={focus} onChange={e => setFocus(e.target.value)}>
        <option value="">全員の関係</option>
        {view.players.map(p => <option value={p.player_id} key={p.player_id}>{p.name}</option>)}
      </select>
      <select aria-label="相関図の日付" value={day} onChange={e => setDay(+e.target.value)}>
        <option value={0}>全日程</option>
        {days.map(d => <option key={d} value={d}>{d}日目</option>)}
      </select>
    </div>
    <div className="relation-types">
      {["すべて", "発言", "判定", "投票"].map(t => <button key={t} type="button" aria-pressed={type === t}
        onClick={() => setType(t)}>{t}</button>)}
    </div>
    <p>発言者・投票者 → 相手。※は表現からの推定です。↗ から元の発言へ移動できます。</p>
    {!visible.length && <p>該当する公開記録はまだありません。</p>}
    {days.map(d => {
      const rows = visible.filter(link => link.day === d);
      if (!rows.length) return null;
      return <div key={d}>
        <h4>{d}日目</h4>
        {[...new Set(rows.map(r => r.from))].map(from => <div key={from} className="relation-group">
          {node(from)}
          <div>{rows.filter(r => r.from === from).map(({ kind, source, to, round, inferred }, i) => {
            const label = kind + (inferred ? "※" : "") + (round ? " " + round + "回目" : "");
            return <div className="relation-edge" key={i} data-kind={kind}>
              {source ? <button type="button" onClick={() => onMessage(source)}>{label} ↗</button> : <span>{label}</span>}
              {node(to)}
            </div>;
          })}</div>
        </div>)}
      </div>;
    })}
  </section>;
}
