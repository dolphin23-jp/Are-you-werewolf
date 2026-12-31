import { ROLE_LABELS, type GameView, type PublicPlayer, type RoleName } from "../../api/types";

type PublicHistory = Pick<GameView, "players" | "co_declarations" | "speech_events" | "public_result_claims">;

// Death day is the engine day (night D precedes the discussion on D+1).
// Reconstruct standing public statements at that cutoff, even after a later correction.
export function deathNotice(view: PublicHistory, p: PublicPlayer) {
  if (p.alive || p.death_day === null) return "";
  if (p.death_cause === "first_victim") return "初日犠牲者（" + p.name + "）が死亡しました";
  const day = p.death_day;
  const id = p.player_id;
  const name = (key: string) => view.players.find((x) => x.player_id === key)?.name ?? key;
  let role: RoleName | null =
    view.co_declarations.find((c) => c.day <= day && c.player_id === id)?.claimed_role ?? null;
  const results = new Map<string, boolean>();
  for (const c of view.public_result_claims ?? []) {
    if (c.day <= day && c.target_id === id && c.result_type === "seer") results.set(c.claimant_id, c.is_werewolf);
  }
  for (const e of view.speech_events ?? []) {
    if (e.day > day || e.confidence < 0.8) continue;
    if (e.actor_id === id) {
      if (e.event_type === "role_retraction") role = null;
      if (e.event_type === "role_claim" || e.event_type === "role_switch") role = e.role;
    }
    if (e.target_id !== id || e.role !== "seer") continue;
    if (e.event_type === "result_retraction") results.delete(e.actor_id);
    if (
      (e.event_type === "ability_result" || e.event_type === "result_correction") &&
      e.result_is_werewolf !== null
    )
      results.set(e.actor_id, e.result_is_werewolf);
  }
  const groups = [true, false].flatMap((black) => {
    const authors = [...results].filter(([, b]) => b === black).map(([actor]) => name(actor));
    return authors.length ? [authors.join("・") + "から" + (black ? "黒" : "白") + "判定"] : [];
  });
  const context = [role && ROLE_LABELS[role] + "CO", ...groups].filter(Boolean).join(" / ");
  const subject =
    role && groups.length === 0
      ? ROLE_LABELS[role] + "COをしていた" + p.name
      : !role && groups.length === 1
        ? groups[0] + "を受けていた" + p.name
        : p.name;
  const suffix = subject === p.name && context ? "（" + context + "）" : "";
  if (p.death_cause === "executed")
    return (context ? subject + "が投票で処刑されました" : "投票の結果、" + subject + "が処刑されました") + suffix;
  return subject + "が死体となって発見されました" + suffix;
}
