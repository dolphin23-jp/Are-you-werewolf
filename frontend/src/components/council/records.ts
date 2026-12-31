import type { PublicPlayer, GameView } from "../../api/types";
import { deathDay } from "./publicDay";

export function deathLabel(player: PublicPlayer, revealed = false) {
  const day = deathDay(player);
  if (player.alive) return "生存";
  if (day === null) return "死亡";
  if (player.death_cause === "executed") return day + "日目・投票で処刑";
  const cause = player.death_cause === "first_victim" ? "初日犠牲者"
    : revealed && player.death_cause === "attacked" ? "人狼の襲撃"
      : revealed && player.death_cause === "cursed" ? "呪殺" : "夜の犠牲者";
  return day + "日目朝・" + cause;
}

export function deathBadge(player: PublicPlayer) {
  const day = deathDay(player);
  return day === null ? "†" : day + (player.death_cause === "executed" ? "処" : "朝");
}

export interface Note {
  mark: string;
  text: string;
}
export const noteKey = (view: Pick<GameView, "session_id" | "your_player_id">, player: string) =>
  ["werewolf", "notes", view.session_id, view.your_player_id, player].join(":");

export function readNote(key: string): Note {
  try {
    const note = JSON.parse(sessionStorage.getItem(key) ?? "null");
    if (typeof note?.mark === "string" && typeof note?.text === "string") return note;
  } catch {
    // Storage can be blocked by the browser.
  }
  return { mark: "", text: "" };
}
