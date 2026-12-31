import { useEffect, useId, useRef, type CSSProperties, type ReactNode } from "react";
import type { GameView, Phase } from "../../api/types";
import { playCue } from "../../sound/audio";
import { Portrait } from "./Portrait";
import type { targetAction } from "./targetAction";
import "./phaseEffects.css";

type Action = NonNullable<ReturnType<typeof targetAction>>;

// Stable positions keep the dust moving continuously through polling updates.
const motes = Array.from({ length: 24 }, (_, i) => ({
  left: (i * 37 + 2) % 100 + "%",
  top: (i * 23 + 8) % 94 + "%",
  width: 1.5 + i % 3 + "px",
  animationDuration: 7 + i % 6 + "s",
  animationDelay: -(i * 3.7 % 9) + "s",
  "--drift": (i % 2 ? -1 : 1) * (12 + (i % 5) * 8) + "px",
} as CSSProperties));

export function PhaseEffects({ view }: { view: GameView }) {
  const { day, phase, vote_round } = view;
  const turn = day + ":" + phase + (phase === "runoff" ? ":" + vote_round : "");
  return (
    <div className="phase-fx" aria-hidden="true">
      <div className="phase-fx__light" />
      <div className="phase-fx__rays" />
      {motes.map((style, i) => <i style={style} key={i} />)}
      <div key={turn} className="phase-fx__arrival" />
    </div>
  );
}

// Engraved symbols share the same brass setting as the portraits around the table.
export function Emblem({ kind }: { kind: Action["kind"] | "night" | "dawn" | "done" }) {
  return <svg className="ritual-seal" viewBox="0 0 52 52" fill="none" stroke="currentColor"
    strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <circle cx="26" cy="26" r="23" strokeWidth=".7" opacity=".65" />
    <path d="M6 23A20 20 0 0 1 23 6M29 6A20 20 0 0 1 46 23M46 29A20 20 0 0 1 29 46M23 46A20 20 0 0 1 6 29"
      strokeWidth=".8" />
    <path fill="currentColor" stroke="none" d="M26 0l2 5-2 5-2-5zM26 52l2-5-2-5-2 5zM0 26l5-2 5 2-5 2zM52 26l-5-2-5 2 5 2z" />
    {kind === "night" && <>
      <path d="M26 13a13 13 0 1 0 13 15 12 12 0 0 1-13-15Z" fill="currentColor" fillOpacity=".23" />
      <path d="M34 13v10m-5-5h10" />
    </>}
    {kind === "dawn" && <>
      <path d="M18 30a8 8 0 0 1 16 0m-21 0h26m-22 4h18m-14 4h10M26 13v6m-11 0 4 4m18-4-4 4m-20 2 2 1m24-1-2 1" />
      <path d="M20 15l1 3m11-3-1 3" />
    </>}
    {kind === "vote" && <>
      <path d="M26 14v22m-6 2q6-5 12 0H20ZM15 20l11-3 11 3M17 20l-5 11q5 7 10 0ZM35 20l-5 11q5 7 10 0Z" />
      <path d="M12 31h10m8 0h10" />
      <circle cx="26" cy="15" r="2" fill="currentColor" />
    </>}
    {kind === "divine" && <>
      <path d="M11 26Q26 8 41 26 26 44 11 26ZM26 12v3m-8 0 2 3m14-3-2 3M26 37v3m-8-3 2-3m14 3-2-3" />
      <circle cx="26" cy="26" r="6" />
      <path d="M26 22l2 4-2 4-2-4Z" fill="currentColor" />
    </>}
    {kind === "guard" && <>
      <path d="M26 12q-7 5-12 5c0 11 4 18 12 23 8-5 12-12 12-23q-5 0-12-5Z" />
      <path d="M26 18l2 6 5 1-5 2-2 7-2-7-5-2 5-1Z" fill="currentColor" />
    </>}
    {kind === "attack" && <>
      <path d="M16 29 13 15l9 5 4-2 4 2 9-5-3 14-4 2-4 7h-4l-4-7Zm4-3 3 2m9-2-3 2" />
      <path d="M24 34h4l-2 3Z" fill="currentColor" />
    </>}
    {kind === "done" && <path className="ritual-check" d="m15 26 8 8 15-17" strokeWidth="3" />}
  </svg>;
}

export function PhaseSeal({ phase }: { phase: Phase }) {
  const kind = phase === "night" || phase === "dawn" ? phase : "vote";
  return <div className="ritual-crest" aria-hidden="true"><Emblem kind={kind} /></div>;
}

export function ActionStatus({ text, note, confirmed, phase }: {
  text: string;
  note?: string;
  confirmed?: boolean;
  phase: Phase;
}) {
  return <div className="panel ritual-status" role="status">
    {confirmed ? <Emblem kind="done" /> : <PhaseSeal phase={phase} />}
    <p>{text}</p>
    {note && <small>{note}</small>}
  </div>;
}

interface ActionFormProps {
  action: Action;
  target: string;
  title: string;
  note?: string;
  submitting: boolean;
  onSelect: (id: string) => void;
  onSubmit: () => void;
  onSkip?: () => void;
  shortcut?: ReactNode;
  optionNote?: (id: string) => string | undefined;
}

export function ActionForm({
  action, target, title, note, submitting, onSelect, onSubmit, onSkip, shortcut, optionNote,
}: ActionFormProps) {
  const { kind, label, candidates } = action;
  const voting = kind === "vote";
  const candidate = candidates.find((p) => p.player_id === target);
  const hint = useId();
  const form = useRef<HTMLDivElement>(null);
  const previous = useRef("");
  useEffect(() => {
    // Seat prefills and native select changes share one valid-target cue.
    if (target && previous.current !== target) playCue("target");
    previous.current = target;
    if (!target) return;
    const hall = form.current?.closest(".council");
    const seats = hall?.querySelectorAll<HTMLButtonElement>(".seat[data-player-id]");
    const seat = Array.from(seats ?? []).find((button) => button.dataset.playerId === target);
    if (!seat) return;
    seat.dataset.aim = kind;
    return () => { delete seat.dataset.aim; };
  }, [target, kind]);

  const text = candidate ? candidate.name + (voting ? "に" : "を") + label : label;
  return <div className={`panel ritual-form ${voting ? "vote-panel" : "night-action-panel"}`}
    ref={form} data-action={kind} aria-busy={submitting}>
    <h3><Emblem kind={kind} />{title}</h3>
    {note && <p className={voting ? "vote-panel__note" : "night-proposals"}>{note}</p>}
    <div className="ritual-choice" data-annotated={candidate && optionNote?.(candidate.player_id) ? true : undefined}>
      {candidate && <Portrait key={candidate.player_id} playerId={candidate.player_id} />}
      <select aria-label={voting ? "投票先" : "夜の行動の対象"}
        value={target} onChange={(e) => onSelect(e.target.value)} disabled={submitting}>
        <option value="">{voting ? "投票先を選択..." : "対象を選択..."}</option>
        {candidates.map((p) => {
          const extra = optionNote?.(p.player_id);
          return <option key={p.player_id} value={p.player_id}>{p.name}{extra && " " + extra}</option>;
        })}
      </select>
    </div>
    <button type="button" className="btn btn--primary ritual-submit" aria-label={label}
      aria-describedby={candidate ? hint : undefined} disabled={!candidate || submitting} onClick={onSubmit}>
      <span key={target} id={hint} aria-live="polite">{submitting ? (voting ? "投票中…" : "送信中…") : text}</span>
    </button>
    {shortcut}
    {onSkip && <button className="btn ritual-skip" type="button" disabled={submitting} onClick={onSkip}>
      占わずに進める
    </button>}
  </div>;
}
