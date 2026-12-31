import type { GameView } from "../../api/types";

export type LinkKind = "疑い" | "擁護" | "投票宣言" | "投票" | "白申告" | "黒申告";
export type Link = {
  from: string;
  to: string;
  kind: LinkKind;
  day: number;
  source?: string;
  round?: number;
  inferred?: boolean;
};

// Limit the fallback to explicit Japanese statements. Never turn a name
// mentioned in a question, quote, or conditional into an accusation.
function statedPosition(line: string, name: string): LinkKind | undefined {
  if (!name || /[?？「」『』]|なら|場合|昨日|かも|けど|撤回|と言|って言|じゃない|ではない|なかった|ません|反対/.test(line)) return;
  const index = line.indexOf(name);
  if (index < 0) return;
  const before = line.slice(0, index);
  const after = line.slice(index + name.length).replace(/^(?:さん|くん|君|ちゃん)/, "");
  if (/^(?:今日の)?指定[:：→]?$/.test(before) && !after) return "投票宣言";
  if (!/^(?:(?:私|僕|俺)(?:は|が)|今日(?:は)?|今は|今のところ|今の所|現時点では|まだ|まず|一旦|やっぱり|[、,])*$/u.test(before)) return;
  if (/^(?:に(?:投票(?:する|します|したい)|入れ(?:る|ます|たい))|を吊(?:る|りたい|ろう)|の処刑を提案します|にする)(?:よ|ね|わ|ぞ|な|と思う|と思います)?$/.test(after)) return "投票宣言";
  if (/^(?:を疑って(?:る|いる|います)|を疑う|(?:が|は)(?:怪しい|黒い|黒寄り|偽物|偽|人狼|気になる)|を黒(?:で|く)見て(?:る|いる|います))(?:だ|です|よ|ね|な|と思う|と思います)*$/.test(after)) return "疑い";
  if (/^(?:を(?:信じて(?:る|いる|います)|信じる|かばう|庇う|擁護する)|(?:は|が)(?:村寄り|村目|白い|白寄り|信用できる|本物|真)|を白(?:で|く)見て(?:る|いる|います))(?:だ|です|よ|ね|な|と思う|と思います)*$/.test(after)) return "擁護";
}

export function publicLinks(view: GameView): Link[] {
  const links: Link[] = [];
  const messages = view.public_chat.filter(m => m.channel === "public");
  const byId = new Map(messages.map(m => [m.message_id, m]));
  const players = [...view.players].sort((a, b) => b.name.length - a.name.length);
  const seen = new Set<string>();
  for (const e of view.speech_events ?? []) {
    const kind = e.event_type === "accusation" ? "疑い" : e.event_type === "defense" ? "擁護"
      : e.event_type === "vote_intention" ? "投票宣言" : null;
    if (!kind || !e.target_id || byId.get(e.source_message_id)?.author_id !== e.actor_id) continue;
    links.push({ day: e.day, from: e.actor_id, to: e.target_id, kind, source: e.source_message_id });
    seen.add(e.source_message_id);
  }
  for (const m of messages) {
    if (seen.has(m.message_id) || m.quote || /[「」『』]/.test(m.content)) continue;
    for (const line of m.content.split(/[。!！\n]/).map(s => s.replace(/\s/g, ""))) {
      for (const p of players) {
        if (p.player_id === m.author_id) continue;
        const kind = statedPosition(line, p.name);
        if (!kind || players.filter(q => q.name === p.name).length !== 1) continue;
        links.push({ day: m.day, from: m.author_id, to: p.player_id, kind, source: m.message_id, inferred: true });
        break;
      }
    }
  }
  for (const claim of view.public_result_claims ?? []) {
    links.push({
      day: claim.day, from: claim.claimant_id, to: claim.target_id, kind: claim.is_werewolf ? "黒申告" : "白申告",
      source: byId.has(claim.source_message_id ?? "") ? claim.source_message_id : undefined,
    });
  }
  for (const v of view.vote_history) {
    links.push({ day: v.day, from: v.voter_id, to: v.target_id, kind: "投票", round: v.round });
  }
  return links.sort((a, b) => b.day - a.day);
}
