import { useGameSocket } from "./api/useGameSocket";
import { useGamePolling } from "./api/useGamePolling";
import { WelcomeScreen } from "./components/screens/WelcomeScreen";
import { RoleRevealScreen } from "./components/screens/RoleRevealScreen";
import { MainGameScreen } from "./components/screens/MainGameScreen";
import { useGameStore } from "./state/gameStore";
import { GameSound, SoundButton } from "./sound/GameSound";

export default function App() {
  const screen = useGameStore((s) => s.screen);
  const end = useGameStore((s) => s.view?.phase === "game_over");
  useGameSocket();
  useGamePolling();

  return <>
    <GameSound />
    {(screen !== "main" || end) && <SoundButton floating />}
    {screen === "welcome" && <WelcomeScreen />}
    {screen === "role-reveal" && <RoleRevealScreen />}
    {screen === "main" && <MainGameScreen />}
  </>;
}
