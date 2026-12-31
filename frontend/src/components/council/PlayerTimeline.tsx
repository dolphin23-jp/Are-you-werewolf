import { useState } from "react";
import type { GameView, PublicPlayer } from "../../api/types";
import { ROLE_LABELS } from "../../api/types";
import { deathDay } from "./publicDay";
import { deathLabel } from "./records";

interface Entry {
  kind: string;
  text: string;
  source?: string;
}

// Keep historical statements (including retracted ones) in public chat order.
// The active results list on the profile only shows claims that still stand.
function timeline(view: GameView, player: PublicPlayer) {
  const id = player.player_id;
  const name = (pid: string) => view.players.find(p => p.player_id === pid)?.name ?? pid;
  const records = new Map<number, Entry[]>();
  const add = (day: number, entry: Entry) => {
    const list = records.get(day) ?? [];
    list.push(entry);
    records.set(day, list);
  };
  const died = deathDay(player);
  const death = { kind: "死亡", text: deathLabel(player) };
  if (died !== null && player.death_cause !== "executed") add(died, death);
  const chat = view.public_chat.filter(m => m.channel === "public");
  const sources = new Set(chat.map(m => m.message_id));
  const events = (view.speech_events ?? []).filter(e => e.actor_id === id || e.target_id === id);
  const covered = new Set(events.filter(e => e.event_type.startsWith("ability_") || e.event_type.startsWith("result_"))
    .map(e => e.source_message_id));
  const claims = (view.public_result_claims ?? []).filter(c =>
    (c.claimant_id === id || c.target_id === id) && !covered.has(c.source_message_id ?? ""));
  const addClaim = (c: typeof claims[number]) => add(c.day, {
    kind: c.result_type === "seer" ? "占い申告" : "霊媒申告",
    text: name(c.claimant_id) + " → " + name(c.target_id) + (c.is_werewolf ? " ● 黒" : " ○ 白"),
    source: c.source_message_id && sources.has(c.source_message_id) ? c.source_message_id : undefined,
  });
  for (const m of chat) {
    const source = m.message_id;
    if (m.author_id === id) add(m.day, { kind: "発言", text: m.content, source });
    for (const e of events.filter(e => e.source_message_id === source && e.actor_id === m.author_id)) {
      const actor = name(e.actor_id);
      const target = e.target_id ? " → " + name(e.target_id) : "";
      if (e.event_type === "ability_result" || e.event_type === "result_correction") {
        const kind = e.event_type === "result_correction" ? "判定訂正" : e.role === "medium" ? "霊媒申告" : "占い申告";
        const color = e.result_is_werewolf === null ? "" : e.result_is_werewolf ? " ● 黒" : " ○ 白";
        add(m.day, { kind, text: actor + target + color, source });
      } else if (e.event_type === "result_retraction" || e.event_type === "role_retraction") {
        add(m.day, { kind: "撤回", text: actor + (e.event_type === "role_retraction" ? " がCOを撤回" : target + " の判定を撤回"), source });
      } else if (e.role && (e.event_type === "role_claim" || e.event_type === "role_switch")) {
        add(m.day, { kind: "CO", text: actor + " が" + ROLE_LABELS[e.role] + "を宣言", source });
      } else if (e.event_type === "partner_claim") {
        add(m.day, { kind: "共有申告", text: actor + target, source });
      }
    }
    claims.filter(c => c.source_message_id === source).forEach(addClaim);
  }
  claims.filter(c => !sources.has(c.source_message_id ?? "")).forEach(addClaim);
  for (const v of view.vote_history) {
    if (v.voter_id !== id && v.target_id !== id) continue;
    const previous = view.vote_history.find(p => p.day === v.day && p.round === v.round - 1 && p.voter_id === v.voter_id);
    const change = previous && previous.target_id !== v.target_id ? "（" + name(previous.target_id) + "から変更）" : "";
    add(v.day, {
      kind: (v.voter_id === id ? "投票" : "得票") + " " + v.round + "回目",
      text: name(v.voter_id) + " → " + name(v.target_id) + change,
    });
  }
  if (died !== null && player.death_cause === "executed") add(died, death);
  return [...records].sort(([a], [b]) => b - a);
}

export function PlayerTimeline({ view, player, onMessage }: {
  view: GameView; player: PublicPlayer; onMessage?: (id: string) => void;
}) {
  const [selected, setSelected] = useState(0);
  const days = timeline(view, player);
  return <section className="profile-timeline">
    <div className="timeline-heading">
      <h4>人物別年表</h4>
      <select value={selected} onChange={e => setSelected(Number(e.target.value))} aria-label="年表の日付">
        <option value={0}>全日程</option>
        {days.map(([day]) => <option key={day} value={day}>{day}日目</option>)}
      </select>
    </div>
    {!days.length && <p>まだ公開された記録がありません。</p>}
    {days.filter(([d]) => !selected || d === selected).map(([day, list]) =>
      <div key={day}>
        <h4>{day}日目</h4>
        <ol>
          {list.map(({ text, source, kind }, index) => <li key={index}>
            {source && onMessage ? <button type="button" onClick={() => onMessage(source)}>
              <small>{kind} 元の発言へ ↗</small>{text}
            </button> : <><small>{kind}</small>{text}</>}
          </li>)}
        </ol>
      </div>)}
  </section>;
}
