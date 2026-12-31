import { useEffect, useState } from "react";
import type { GameView, PublicPlayer } from "../../api/types";

const labels = {
  vote: "投票する",
  divine: "占う",
  guard: "護衛する",
  attack: "襲撃する",
};

interface TargetAction {
  kind: keyof typeof labels;
  label: string;
  candidates: PublicPlayer[];
}

// Keep seats and the final confirmation form on the same eligibility rules.
export function targetAction(view: GameView): TargetAction | null {
  const { players, your_player_id: me, your_role: role, phase, day } = view;
  if (phase === "night" && view.night_resolving) return null;
  if (!players.some((p) => p.player_id === me && p.alive)) return null;

  let kind: TargetAction["kind"];
  const exclude = new Set([me]);
  if (phase === "voting" || phase === "runoff") {
    if (view.has_voted_current_round) return null;
    kind = "vote";
  } else if (phase === "night" && role === "seer") {
    kind = "divine";
    if (view.first_victim_id) exclude.add(view.first_victim_id);
  } else if (phase === "night" && role === "hunter" && day > 0) {
    kind = "guard";
  } else if (phase === "night" && role === "werewolf" && day > 0 && view.is_alpha_wolf) {
    kind = "attack";
    for (const ally of view.allies) exclude.add(ally);
  } else {
    return null;
  }

  const tied = kind === "vote" ? view.runoff_candidates : [];
  const candidates = players.filter(
    (p) => p.alive && !exclude.has(p.player_id) && (!tied.length || tied.includes(p.player_id)),
  );
  return { kind, label: labels[kind], candidates };
}

export interface TargetProps {
  selection?: { id: string };
}

export function useSelectedTarget(
  action: TargetAction | null,
  turnKey: string | null,
  selection: TargetProps["selection"],
) {
  const [selected, setSelected] = useState("");
  useEffect(() => setSelected(""), [turnKey]);
  // A new selection object means a deliberate tap, even on the same seat.
  useEffect(() => {
    if (selection) setSelected(selection.id);
  }, [selection]);

  const valid = action?.candidates.some((p) => p.player_id === selected);
  return [valid ? selected : "", setSelected] as const;
}
