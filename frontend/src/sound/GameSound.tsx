import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { type GameView } from "../api/types";
import { Sheet } from "../components/council/Sheet";
import { useGameStore, type Screen } from "../state/gameStore";
import { changeSound, playCue, setHidden, setMusic, unlockSound, useSound, type Cue } from "./audio";

function scene(screen: Screen, view: GameView | null): Cue | null {
  if (!view || screen === "welcome") return null;
  if (screen === "role-reveal") return view.your_role ? "reveal" : null;
  switch (view.phase) {
    case "waiting": return null;
    case "dawn":
      return view.players.some(p => !p.alive && p.death_day === view.day && p.death_cause !== "executed")
        ? "loss" : "dawn";
    case "vote_result": return "verdict";
    case "game_over": return view.is_draw ? "draw" : view.winner;
    default: return view.phase;
  }
}

// Listen on click so pointer, touch and keyboard activation give the same feedback.
// Action panels play their own cue only once the server accepts a choice.
function feedback(event: MouseEvent) {
  const button = event.target instanceof Element && event.target.closest("button, summary, a");
  if (!button || button.matches(":disabled, [aria-disabled=true]") ||
      button.closest(".sound-settings, .sound-trigger")) return;
  unlockSound();
  if (button.matches(".phase-announcement .btn--primary, .advance-actions .btn--primary, .ritual-submit, .player-details__target, .chat-composer__row .btn, .chat-message__actions button:first-child[aria-pressed=false]")) return;
  if (button.matches(".seat, .nb-person, .chat-message__author")) return playCue("inspect");
  if (button.matches(".tool:not(.advance), .handbook-head button, .nb-nav button, .tally-link, .chat-dock__bar, .replay-open, summary")) {
    return playCue("page");
  }
  playCue("tap");
}

export function GameSound() {
  const cue = useGameStore(s => scene(s.screen, s.view));
  const day = useGameStore(s => s.screen === "main" ? s.view?.day : undefined);
  const round = useGameStore(s => s.view?.phase === "runoff" ? s.view.vote_round : undefined);
  const error = useGameStore(s => s.error);
  const reduced = useSound(s => s.reduced);
  const previous = useRef<Cue | null>(null);
  const wait = useGameStore(s => s.screen === "main" && s.view?.phase === "discussion" &&
    s.view.awaiting_your_speech && !s.view.discussion_paused ? s.view.speech_wait_token ?? "turn" : null);

  useLayoutEffect(() => {
    document.documentElement.dataset.motion = reduced ? "reduced" : "system";
    return () => { delete document.documentElement.dataset.motion; };
  }, [reduced]);

  useEffect(() => {
    function visibility() { setHidden(document.hidden); }
    function hide() { setHidden(true); }
    visibility();
    document.addEventListener("click", feedback, true);
    document.addEventListener("submit", unlockSound, true);
    document.addEventListener("visibilitychange", visibility);
    window.addEventListener("pagehide", hide);
    window.addEventListener("pageshow", visibility);
    return () => {
      document.removeEventListener("click", feedback, true);
      document.removeEventListener("submit", unlockSound, true);
      document.removeEventListener("visibilitychange", visibility);
      window.removeEventListener("pagehide", hide);
      window.removeEventListener("pageshow", visibility);
    };
  }, []);

  useEffect(() => {
    const dark = cue === "night" || cue === "voting" || cue === "runoff" || cue === "verdict" || cue === "werewolf";
    setMusic(dark ? "midnight" : "council");
    const last = previous.current;
    previous.current = cue;
    if (!cue) return;
    // The Pages engine can return the first line with the discussion itself,
    // or resolve a whole AI-only night between two consecutive views.
    if (cue === "discussion" && useGameStore.getState().view?.public_chat.some(m => m.day === day)) return;
    const morning = cue === "dawn" || cue === "loss";
    const overnight = last === "verdict" && morning;
    if (overnight) playCue("night");
    const afterChoice = last === "night" || last === "voting" || last === "runoff";
    if (!afterChoice && !overnight) return playCue(cue);
    // Let the confirmation land first. Never play a delayed cue over a new phase.
    const timer = window.setTimeout(() => playCue(cue), overnight ? 850 : 340);
    return () => window.clearTimeout(timer);
  }, [cue, day, round]);

  useEffect(() => { if (wait) playCue("turn"); }, [wait]);
  useEffect(() => { if (error) playCue("error"); }, [error]);
  return null;
}

function Speaker({ quiet }: { quiet: boolean }) {
  return <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true">
    <path d="M3 9h4l5-5v16l-5-5H3z" fill="currentColor" fillOpacity=".18" />
    <path d={quiet ? "M16 9l6 6m0-6-6 6" : "M16 8q3 4 0 8M19 5q6 7 0 14"} />
  </svg>;
}

function Settings() {
  const { muted, music, effects, reduced } = useSound();
  const supported = Boolean(window.AudioContext);
  return <div className="sound-mixer">
    <button type="button" className="sound-mute" aria-pressed={muted} onClick={() => {
      changeSound({ muted: !muted });
      if (muted) unlockSound();
    }}>
      <Speaker quiet={muted} />
      すべて消音
      <span className="sound-switch" aria-hidden="true" />
    </button>
    {(["music", "effects"] as const).map(key => {
      const label = key === "music" ? "BGM" : "効果音";
      const value = key === "music" ? music : effects;
      return <label key={key} className="sound-slider">
        <span>{label}</span><strong>{value}%</strong>
        <input type="range" min="0" max="100" aria-label={label} value={value} disabled={muted}
          onChange={e => { changeSound({ [key]: e.target.valueAsNumber }); unlockSound(); }} />
      </label>;
    })}
    <div className="sound-listen">
      <span>{!supported ? "このブラウザーでは音を再生できません" : muted ? "消音中" :
        !music && !effects ? "音量が両方とも0です" : "BGMは場面に合わせて切り替わります"}</span>
      <button type="button" className="btn" disabled={!supported || muted || !(music || effects)}
        onClick={() => { unlockSound(); playCue("divine"); }}>試聴</button>
    </div>
    <button type="button" className="sound-reduced" aria-pressed={reduced}
      onClick={() => { changeSound({ reduced: !reduced }); playCue("tap"); }}>
      演出の動きを減らす
      <span className="sound-switch" aria-hidden="true" />
    </button>
    <small>端末の「視差効果を減らす」設定も反映します。</small>
  </div>;
}

export function SoundButton({ floating = false }: { floating?: boolean }) {
  const [open, setOpen] = useState(false);
  const quiet = useSound(s => s.muted || (!s.music && !s.effects));
  return <>
    <button className={"tool sound-trigger" + (floating ? " sound-floating" : "")}
      type="button" title="音と演出" aria-label="音と演出" aria-haspopup="dialog" aria-expanded={open}
      onClick={() => setOpen(true)}>
      <Speaker quiet={quiet} />
      {floating && <span>音と演出</span>}
    </button>
    {open && createPortal(<div className="sound-settings" onKeyDown={e => e.stopPropagation()}>
      <Sheet title="音と演出" onDismiss={() => setOpen(false)}><Settings /></Sheet>
    </div>, document.body)}
  </>;
}
