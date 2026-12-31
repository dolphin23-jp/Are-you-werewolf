import {deathNotice} from "../council/deathNotice";
import { type ChatMessage, type DebugView, ROLE_LABELS } from "../../api/types";
import { deathLabel } from "../council/records";

export interface ReplayFrame {
  chapter: string;
  title: string;
  lines: string[];
  speaker?: string;
  channel?: ChatMessage["channel"];
  quote?: string | null;
  deaths?: string[];
}

const channels = { public: "全体", wolf: "人狼", freemason: "共有者" };

export function replayFrames(game: DebugView): ReplayFrame[] {
  if (game.phase !== "game_over") return [];
  const names = new Map(game.players.map(p => [p.player_id, p.name]));
  const name = (id: string) => names.get(id) ?? id;
  const frames: ReplayFrame[] = [];
  const say = (chapter: string, m: ChatMessage) => {
    const speaker = game.players.find(p => p.player_id === m.author_id);
    frames.push({
      chapter, speaker: m.author_id, channel:m.channel, quote:m.quote,
      title: channels[m.channel] + " · " + name(m.author_id) + (speaker ? "（" + ROLE_LABELS[speaker.role] + "）" : ""),
      lines: [m.content],
    });
  };
  const died = (ids: string[]) => ids.map(id => {
    const p = game.players.find(p => p.player_id === id);
    return p ? deathNotice(game,p)+" · "+deathLabel(p,true) : name(id);
  });
  // Older games lack last_resolved_night. Never add a dawn after a decisive execution.
  const lastNight = game.last_resolved_night ?? Math.max(game.day - 1,
    ...game.death_records.filter(r => r.cause !== "executed").map(r => r.day),
    ...game.attack_records.map(r => r.day), ...game.divine_records.map(r => r.day));
  for (let d = 0; d <= Math.max(game.day, lastNight + 1); d++) {
    const day = d + "日目";
    const night = d === 0 ? "初夜" : day + "の夜";
    const chats = game.chat_log.filter(m => m.day === d);
    const privateNight = (m: ChatMessage) => m.phase === "night" || (!m.phase && m.channel !== "public");
    if (d > 0 && d <= lastNight + 1) {
      const victims = game.death_records.filter(r => r.day === d - 1 && r.cause !== "executed").map(r => r.player_id);
      frames.push({ chapter: day + "の朝", title: "夜明け", deaths: victims,
        lines: victims.length ? died(victims) : ["犠牲者なし"] });
      game.chat_log.filter(m => m.day === d - 1 && m.phase === "dawn").forEach(m => say(day + "の朝", m));
    }
    const afterVote = (m: ChatMessage) => m.phase === "vote_result";
    chats.filter(m => m.phase !== "dawn" && !privateNight(m) && !afterVote(m))
      .forEach(m => say(day + "の議論", m));
    const votes = game.vote_records.filter(v => v.day === d);
    const rounds = [...new Set(votes.map(v => v.round))].sort((a, b) => a - b);
    for (const round of rounds) {
      const counts = new Map<string, string[]>();
      for (const v of votes.filter(v => v.round === round)) {
        const last = votes.find(prev => prev.round === round - 1 && prev.voter_id === v.voter_id);
        const changed = last && last.target_id !== v.target_id;
        counts.set(v.target_id, [...(counts.get(v.target_id) ?? []), name(v.voter_id) + (changed ? "※" : "")]);
      }
      frames.push({ chapter: day + "の投票", title: round === 1 ? "初回投票" : "決選 " + round + "回目（※票替え）",
        lines: [...counts].sort((a, b) => b[1].length - a[1].length)
          .map(([id, voters]) => name(id) + "　" + voters.length + "票　← " + voters.join("、")) });
    }
    const executed = game.death_records.filter(r => r.cause === "executed" && r.day === d).map(r => r.player_id);
    if (executed.length) frames.push({ chapter: day + "の投票", title: "処刑結果", deaths: executed, lines: died(executed) });
    chats.filter(afterVote).forEach(m => say(day + "の投票", m));
    chats.filter(privateNight).forEach(m => say(night, m));
    if (d > lastNight) continue;
    const verdict = (black: boolean) => black ? "● 人狼" : "○ 人狼ではない";
    const actions = [
      ...(game.pack_candidates ?? []).filter(r => r.day === d).map(r => "襲撃提案　" + name(r.wolf_id) + " → " + name(r.target_id)),
      ...game.medium_records.filter(r => r.day === d).map(r => "霊媒　" + name(r.medium_id) + " → " + name(r.target_id) + "　" + verdict(r.is_werewolf)),
      ...game.divine_records.filter(r => r.day === d).map(r => "占い　" + name(r.seer_id) + " → " + name(r.target_id) + "　" + verdict(r.is_werewolf)),
      ...game.guard_records.filter(r => r.day === d).map(r => "護衛　" + name(r.hunter_id) + " → " + name(r.target_id)),
      ...game.attack_records.filter(r => r.day === d).map(r => "襲撃　" + name(r.wolf_id) + " → " + name(r.target_id) + (r.succeeded ? "　成功" : "　不成立")),
    ];
    frames.push({ chapter: night, title: "夜の行動", lines: actions.length ? actions : ["能力の実行記録なし"] });
  }
  frames.push({ chapter: "終局", title: game.is_draw ? "引き分け" : "決着", lines: [game.victory_reason] });
  return frames;
}
