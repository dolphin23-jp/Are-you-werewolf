import type { GameView, PublicPlayer } from "../../api/types";

// The engine increments its day counter at the start of discussion, after dawn.
export function displayDay(view: Pick<GameView, "day" | "phase">): number {
  return view.phase === "dawn" ? view.day + 1 : view.day;
}

export function deathDay(player: PublicPlayer): number | null {
  if (player.alive || player.death_day === null) return null;
  return player.death_cause === "executed" ? player.death_day : player.death_day + 1;
}
