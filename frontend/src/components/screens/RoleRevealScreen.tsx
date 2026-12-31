import { ROLE_DEFINITIONS_JA, ROLE_LABELS } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { MoonCrest } from "./MoonCrest";
import "./ceremony.css";

export function RoleRevealScreen() {
  const view = useGameStore((s) => s.view);
  const playerNames = useGameStore((s) => s.playerNames);
  const setScreen = useGameStore((s) => s.setScreen);

  if (!view || !view.your_role) {
    return (
      <div className="screen screen--role-reveal ceremony">
        <p role="status">役職を確認しています...</p>
      </div>
    );
  }

  const role = view.your_role;
  const faction = role === "werewolf" || role === "madman" ? "werewolf" : role === "fox" ? "fox" : "village";
  const allies = role === "werewolf" || role === "freemason" ? view.allies : [];
  const allyNames = allies.map((id) => playerNames[id] ?? view.players.find((p) => p.player_id === id)?.name ?? id);

  const leader = role === "werewolf" && view.players.find(p => p.player_id === view.alpha_wolf_id);
  return (
    <div className="screen screen--role-reveal ceremony" data-faction={faction}>
      <h2>あなたの役職</h2>
      <div className="role-card">
        <MoonCrest emblem={role} />
        <div className="role-card__name">{ROLE_LABELS[role]}</div>
        <p className="role-card__team">
          {faction === "village" ? "村人陣営" : faction === "fox" ? "妖狐陣営" : "人狼陣営"}
        </p>
        <p className="role-card__description">{ROLE_DEFINITIONS_JA[role]}</p>
        {leader && <p className="role-card__allies">アルファ&#x3000;<strong>
          {view.is_alpha_wolf ? "あなた" : leader.name}
        </strong></p>}
        {allyNames.length > 0 && (
          <p className="role-card__allies">仲間 <strong>{allyNames.join("、")}</strong></p>
        )}
      </div>
      <button className="btn btn--primary" onClick={() => setScreen("main")}>
        はじめる
      </button>
    </div>
  );
}
