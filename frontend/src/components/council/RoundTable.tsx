import {ballot,social,readings} from "./mapData";
import {Lines} from "./MapLines";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ROLE_LABELS, type GameView } from "../../api/types";
import { speechKind } from "../panels/chatLog";
import { deathBadge, deathLabel, noteKey, readNote } from "./records";
import { crew, tableIntel, type Intel } from "./intelRecords";
import { SeatIntel } from "./TableIntel";
import { Portrait } from "./Portrait";
import { seating, speechLayout } from "./seating";
import "./speechFx.css";

interface Props {
  view: GameView;
  onMark?:(id:string)=>void;
  onInspect: (id: string) => void;
  onMessage: (id: string) => void;
  intel?: Intel;
  localMarks?: Record<string, string>;
  children: ReactNode;
}

// The API can deliver a whole discussion segment in a single update.
// Pace those lines independently of the log, without replaying older days.
function useSpeech(view: GameView) {
  const messages = view.phase === "discussion"
    ? view.public_chat.filter((m) => m.day === view.day && m.channel === "public")
    : [];
  const [cursor, setCursor] = useState(0);
  const last = messages.length - 1;
  const index = view.discussion_paused ? last : Math.min(last, Math.max(cursor, last - 3));
  const id = messages[index]?.message_id;
  useEffect(() => {
    if (!id) return;
    // A manual step is an explicit request to see that exact line now.
    // Also skip the old backlog when automatic play resumes.
    if (view.discussion_paused) {
      setCursor(index);
      return;
    }
    // Keep the current line for three seconds. If nothing else has arrived
    // the last message remains visible until the next speaker starts.
    const timeout = window.setTimeout(() => setCursor(index + 1), 3000);
    return () => window.clearTimeout(timeout);
  }, [id, index, view.discussion_paused]);
  return messages[index];
}

export function RoundTable({ view, onMark, onInspect, onMessage, children, localMarks, intel = tableIntel(view) }: Props) {
  const stage = useRef<HTMLDivElement>(null);
  const [bounds, setBounds] = useState({ width: 900, height: 520 });
  useLayoutEffect(() => {
    if (!stage.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([{ contentRect }]) => {
      setBounds({ width: contentRect.width, height: contentRect.height });
    });
    observer.observe(stage.current);
    return () => observer.disconnect();
  }, []);

  const { rx, ry, size, seats } = useMemo(
    () => seating(bounds.width, bounds.height, view.players.length), [bounds, view.players.length],
  );
  const players = [...view.players].sort((a, b) =>
    Number(b.player_id === view.your_player_id) - Number(a.player_id === view.your_player_id),
  );
  const marks = useMemo(() => Object.fromEntries(view.players.map(({ player_id }) => {
    const key = noteKey(view, player_id);
    return [player_id, localMarks?.[key] ?? readNote(key).mark];
  })), [view, localMarks]);
  const latest = useSpeech(view);
  // A historical line can move through the paced queue, but is not a new arrival.
  const [initialLines] = useState(() => new Set(view.public_chat.map((m) => m.message_id)));
  const live = latest && !initialLines.has(latest.message_id);
  const kind = latest && speechKind(view, latest);
  const label = kind === "claim"
    ? (view.co_declarations.some((c) => c.source_message_id === latest?.message_id) ? "CO" : "判定")
    : kind === "mention" ? "あなたへ" : kind === "reply" ? "返信" : "";
  const speaker = latest
    ? players.findIndex((p) => p.player_id === latest.author_id) : -1;
  const from = seats[speaker];
  const hold=useRef<number>();
  const cancel=()=>window.clearTimeout(hold.current);
  useEffect(()=>()=>window.clearTimeout(hold.current),[]);
  const points=Object.fromEntries(players.map((p,i)=>[p.player_id,seats[i]]));
  const lines = view.phase==="vote_result"
    ? ballot(view,view.day,Math.max(1,...view.vote_history.filter(x=>x.day===view.day).map(x=>x.round)))
    : view.phase==="night"?readings(view,true).filter(x=>x.label.includes("候補")):
      latest?[...social(view),...readings(view,false)].filter(x=>x.source===latest.message_id):[];
  const target=lines[0]&&points[lines[0].to];
  const bubble = speechLayout(rx, ry, size, from);

  return (
    <>
      <div className="table-stage" ref={stage}>
        <div className="table-origin">
          <div className="table-wood" style={{ width: rx * 1.96, height: ry * 1.96 }} />
          <Lines points={points} size={size} edges={lines} opacity={view.phase==="vote_result" ? .85 : .76} skip={view.discussion_paused}/>
          {players.map((player, i) => {
            const { player_id: id, name, alive } = player;
            const me = id === view.your_player_id;
            const team = crew(view, id);
            const waiting = view.outgoing_questions?.filter(q => q.target === id).length;
            const intelText = [!!waiting && "返信待ち " + waiting + "件", team && (me ? "あなた" : "仲間") + "・" + team,
              ...[...intel.personal, ...intel.reports].filter(row => row.target === id).map(intel.describe),
            ].filter(Boolean).join(" ／ ");
            const justDied = !alive && player.death_day === view.day &&
              (player.death_cause === "executed" ? view.phase === "vote_result" : view.phase === "dawn");
            const role = view.co_declarations.find((c) => c.player_id === id)?.claimed_role;
            const { x, y } = seats[i];
            const diameter = size * (1 + .065 * y / ry);
            const typing = view.phase === "discussion" && !view.discussion_paused && view.typing_player_ids?.includes(id);
            return (
              <button
                type="button" key={id} className="seat" data-player-id={id}
                aria-label={`${name}${me ? "（あなた）" : ""}・${alive ? "生存" : "死亡"}の詳細`}
                aria-description={intelText || undefined} data-team={team}
                title={[name, deathLabel(player), marks[id], intelText].filter(Boolean).join(" ・ ")}
                data-toward={x < 0 ? "left" : "right"} data-upper={y < 0} data-axis={Math.abs(x) < rx * .3} data-executed={player.death_cause === "executed"}
                data-alive={alive} data-fallen={justDied || undefined} data-me={me} data-speaking={speaker === i}
                data-speech={speaker === i ? kind : undefined}
                style={{ left: x, top: y, width: diameter, height: diameter, "--lean":(target&&target.x<x?-3:3)+"px","--tilt":(target&&target.x<x?-5:5)+"deg" } as CSSProperties} data-small={diameter < 53}
                data-seat-role={me?view.your_role:undefined} data-directed={Boolean(from&&target&&speaker===i)} data-receives={Boolean(latest&&lines.some(e=>e.to===id))}
                onPointerDown={e=>{if(onMark&&e.button===0){cancel();hold.current=window.setTimeout(()=>onMark(id),550);}}}
                onPointerUp={cancel} onPointerLeave={cancel} onPointerCancel={cancel}
                onContextMenu={e=>{if(onMark)e.preventDefault();}}
                onClick={() => onInspect(id)}
              >
                {live && speaker === i && <span className="seat-signal" key={latest.message_id} aria-hidden="true" />}
                {view.phase==="vote_result"&&lines.some(l=>l.to===id)&&<span className="seat-votes">{lines.filter(l=>l.to===id).length}票</span>}
                <Portrait playerId={id} className="seat-face" />
                <span className="seat-name">
                  {team && <b aria-hidden="true">{team === "アルファ" ? "α" : team === "相方" ? "共" : "狼"}</b>}
                  {name}
                </span>
                {!!waiting && <span className="seat-wait" aria-hidden="true">?{waiting > 1 && waiting}</span>}
                <SeatIntel id={id} intel={intel} />
                {!alive ? <span className="seat-status" aria-label={deathLabel(player)}>{deathBadge(player)}</span>
                  : typing ? <span className="seat-status typing" title="入力中" aria-hidden="true"><i /><i /><i /></span>
                  : role ? <span className="seat-status" title={ROLE_LABELS[role] + "CO"}>{ROLE_LABELS[role][0]}CO</span>
                  : null}
                {marks[id] && <span className="seat-mark" data-mark={marks[id]} aria-label={"自分用の印・" + marks[id]}>
                  {marks[id] === "白寄り" ? "○" : marks[id] === "黒寄り" ? "●" : marks[id]==="要注意"?"!":marks[id][0]}
                </span>}
              </button>
            );
          })}
          {from && latest && (
            <button type="button" key={latest.message_id} className="table-speech"
              data-format={bubble.format} data-speech={kind} data-live={live}
              style={{
                left: bubble.x, top: bubble.y, width: bubble.width,
                "--from-x": `${5 * from.x / rx}px`,
                "--from-y": `${5 * from.y / ry}px`,
              } as CSSProperties}
              onClick={() => onMessage(latest.message_id)}
              aria-label={`${players[speaker].name}の発言をチャットで開く`}>
              <i aria-hidden="true" style={{
                transform: `rotate(${Math.atan2(from.y - bubble.y, from.x - bubble.x)}rad)`,
                width: Math.hypot(from.x - bubble.x, from.y - bubble.y) - size * .61,
              }} />
              <span className="speech-body">
                <strong>{players[speaker].name}{label && <small>{label}</small>}</strong>
                <span>{latest.content}</span>
              </span>
            </button>
          )}
        </div>
      </div>
      {(!from || !latest) && (
        <div className="table-action" style={{ "--action-width": `${Math.min(360, rx * 1.25)}px` } as CSSProperties}>
          {children}
        </div>
      )}
    </>
  );
}
