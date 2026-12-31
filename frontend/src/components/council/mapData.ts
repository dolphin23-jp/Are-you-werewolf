import type { GameView } from "../../api/types";
import { publicLinks } from "./relationships";
import { actionName, recordTime, tableIntel } from "./intelRecords";

export const layers = ["投票", "占い", "関係", "推理", "夜行動", "履歴"] as const;
export type Layer = (typeof layers)[number];
export interface Edge {
  from: string;
  to: string;
  label: string;
  color: string;
  source?: string;
  dash?: boolean;
  old?: boolean;
}
export const red = "#ff827e",
  gold = "#ffdc77",
  blue = "#8ddfff",
  jade = "#71edd0",
  ivory = "#fff5df";
export function ballot(view: GameView, day: number, round: number, compare = false): Edge[] {
  const all = view.vote_history.filter((x) => x.day === day);
  const now = all.filter((x) => x.round === round);
  const counts = now.map((v) => now.filter((x) => x.target_id === v.target_id).length);
  return now.flatMap((v, i) => {
    const from = v.voter_id,
      to = v.target_id;
    const prev = all.find((x) => x.round === round - 1 && x.voter_id === from);
    const change = prev && prev.target_id !== to;
    return [
      ...(change && compare
        ? [{ from, to: prev.target_id, label: "前票", color: ivory, old: true, dash: true }]
        : []),
      {
        from,
        to,
        label: change ? "票替え" : "投票",
        color: change
          ? "#ffab55"
          : from === view.your_player_id
            ? gold
            : counts[i] === Math.max(...counts)
              ? red
              : ivory,
      },
    ];
  });
}
export function social(v: GameView): Edge[] {
  const links: Edge[] = publicLinks(v)
    .filter((l) => l.kind !== "投票" && !l.kind.endsWith("申告"))
    .map((l) => ({
      ...l,
      label: l.day + "日 " + l.kind + (l.inferred ? "（推定）" : ""),
      color: l.kind === "擁護" ? jade : l.kind === "疑い" ? red : gold,
      dash: l.inferred,
    }));
  for (const m of v.public_chat) {
    if (m.channel !== "public") continue;
    const question = /[?？]/.test(m.content);
    const target =
      v.public_chat.find((x) => x.channel === "public" && x.message_id === m.reply_to)?.author_id ??
      (question
        ? v.players.find((p) => m.content.replace(/^[@＠]/, "").startsWith(p.name))?.player_id
        : undefined);
    if (target && target !== m.author_id)
      links.push({
        from: m.author_id,
        to: target,
        source: m.message_id,
        label: m.day + "日 " + (question ? "質問" : "返信"),
        color: question ? gold : ivory,
        dash: true,
      });
  }
  return links;
}
export function readings(v: GameView, personal: boolean): Edge[] {
  const intel = tableIntel(v);
  return (personal ? intel.personal : intel.reports).map((r) => ({
    from: r.actor,
    to: r.target,
    source: r.source,
    dash: r.kind === "proposal" && r.actor !== v.alpha_wolf_id,
    label: recordTime(r) + " " + actionName[r.kind] + (r.black == null ? "" : r.black ? " ●黒" : " ○白"),
    color:
      r.black != null
        ? r.black
          ? red
          : blue
        : r.kind === "guard"
          ? jade
          : r.actor === v.your_player_id
            ? gold
            : red,
  }));
}
export const choices = ["白寄り", "黒寄り", "要注意", "信用", "保留", "狼予想", "狐予想", "狂人予想"];
