import type { GameView, PublicResultClaimRecord } from "../../api/types";
import { displayDay } from "./publicDay";

type Kind = "seer" | "medium" | "guard" | "attack" | "proposal";
export interface TableRecord {
  kind: Kind;
  actor: string;
  target: string;
  /** Night acted on. Public reports without an explicit date keep it unknown. */
  night: number | null;
  reported?: number;
  black?: boolean;
  source?: string;
}

export const actionName = { seer: "占い", medium: "霊媒", guard: "護衛", attack: "襲撃", proposal: "襲撃候補" };
export const nightName = (day: number) => day ? day + "日目の夜" : "初夜";

export function recordTime(record: TableRecord, short = false) {
  if (record.night == null) return record.reported + (short ? "日目報告" : "日目の報告（対象日不明）");
  if (record.kind === "medium") return record.night + (short ? "処" : "日目の処刑");
  return short && record.night ? record.night + "夜" : nightName(record.night);
}

export function publicReport(view: GameView, c: PublicResultClaimRecord): TableRecord {
  const source = c.source_message_id && view.public_chat.some(m => m.channel === "public" &&
    m.author_id === c.claimant_id && m.message_id === c.source_message_id) ? c.source_message_id : undefined;
  return { kind: c.result_type, target: c.target_id, actor: c.claimant_id, black: c.is_werewolf,
    night: c.referenced_day ?? null, reported: c.day, source };
}

export function crew(view: GameView, id: string) {
  if (!view.allies.includes(id) && id !== view.your_player_id) return;
  if (view.your_role === "werewolf") {
    return id === view.alpha_wolf_id || (id === view.your_player_id && view.is_alpha_wolf) ? "アルファ" : "人狼";
  }
  if (view.your_role === "freemason" && id !== view.your_player_id) return "相方";
}

// Consume only the viewer's resolved records. A wolf suggestion is never used as an attack.
export function privateRecords(view: GameView): TableRecord[] {
  const me = view.your_player_id;
  const today = displayDay(view);
  const last = view.last_resolved_night === undefined ? today - 1 : view.last_resolved_night ?? -1;
  const rows: TableRecord[] = [];
  switch (view.your_role) {
    case "seer":
      for (const r of view.your_divine_results) {
        if (r.seer_id === me && r.day <= last) rows.push({
          kind: "seer", actor: me, target: r.target_id, night: r.day, black: r.is_werewolf,
        });
      }
      break;
    case "medium":
      for (const r of view.your_medium_results) {
        if (r.medium_id === me && r.day <= last) rows.push({
          kind: "medium", actor: me, target: r.target_id, night: r.day, black: r.is_werewolf,
        });
      }
      break;
    case "hunter":
      for (const r of view.your_guard_records ?? []) {
        if (r.hunter_id === me && r.day <= last) rows.push({
          kind: "guard", actor: me, target: r.target_id, night: r.day,
        });
      }
      break;
    case "werewolf": {
      const alive = (id: string) => view.players.some(p => p.player_id === id && p.alive);
      for (const r of view.your_pack_attacks ?? []) {
        if (r.day <= last && r.day > 0 && crew(view, r.wolf_id)) rows.push({
          kind: "attack", actor: r.wolf_id, target: r.target_id, night: r.day,
        });
      }
      for (const r of view.your_pack_candidates ?? []) {
        if (r.day === today && r.day > last && r.day > 0 && crew(view, r.wolf_id) &&
          !crew(view, r.target_id) && alive(r.target_id) && alive(r.wolf_id)) rows.push({
          kind: "proposal", actor: r.wolf_id, target: r.target_id, night: r.day,
        });
      }
    }
  }
  return rows.sort((a, b) => (b.night ?? 0) - (a.night ?? 0));
}

export function tableIntel(view: GameView) {
  const names = new Map(view.players.map(p => [p.player_id, p.name]));
  const name = (id: string) => names.get(id) ?? id;
  const reports = (view.public_result_claims ?? []).map(c => publicReport(view, c))
    .reverse().sort((a, b) => b.reported! - a.reported!);
  const personal = privateRecords(view);
  const reporters = [...new Set(reports.map(r => r.actor))].sort((a, b) =>
    view.players.findIndex(p => p.player_id === a) - view.players.findIndex(p => p.player_id === b));
  // Use an unambiguous initial when there is space for only a tiny seal.
  const key = (id: string) => {
    const initial = Array.from(name(id))[0];
    return reporters.filter(pid => name(pid).startsWith(initial)).length === 1 ? initial :
      String.fromCharCode(65 + reporters.indexOf(id));
  };
  const describe = (r: TableRecord) => [
    r.reported != null ? "公開申告" : r.kind === "attack" || r.kind === "proposal" ? "人狼限定" : "自分の記録",
    recordTime(r), name(r.actor) + "の" + actionName[r.kind], "→", name(r.target),
    r.black === undefined ? "" : r.black ? "黒" : "白",
    r.reported != null && r.night != null ? "（" + r.reported + "日目に報告）" : "",
  ].join(" ").trim();
  return { me: view.your_player_id, alpha: view.alpha_wolf_id, reports, personal, name, reporters, key, describe };
}
export type Intel = ReturnType<typeof tableIntel>;
