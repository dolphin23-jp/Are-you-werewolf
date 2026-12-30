import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ROLE_LABELS, type GameView } from "../../api/types";
import { Portrait } from "./Portrait";
import { seating } from "./seating";

interface Props {
  view: GameView;
  onInspect: (id: string) => void;
  onMessage: (id: string) => void;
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
  const index = Math.min(last, Math.max(cursor, last - 3));
  const id = messages[index]?.message_id;
  useEffect(() => {
    if (!id) return;
    // Keep the current line for three seconds. If nothing else has arrived
    // the last message remains visible until the next speaker starts.
    const timeout = window.setTimeout(() => setCursor(index + 1), 3000);
    return () => window.clearTimeout(timeout);
  }, [id, index]);
  return messages[index];
}

export function RoundTable({ view, onInspect, onMessage, children }: Props) {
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
  const latest = useSpeech(view);
  const speaker = latest
    ? players.findIndex((p) => p.player_id === latest.author_id) : -1;
  const from = seats[speaker];
  const bubbleWidth = Math.min(365, rx * 1.17);
  const dx = from ? from.x * Math.min(.42, Math.max(0, .89 - (bubbleWidth + size + 16) / (2 * rx))) : 0;
  const dy = from ? from.y * Math.min(.45, Math.max(0, .9 - (size + 142) / (2 * ry))) : 0;

  return (
    <div className="table-stage" ref={stage}>
      <div className="table-origin">
        <div className="table-wood" style={{ width: rx * 1.96, height: ry * 1.96 }} />
        {players.map((player, i) => {
          const { player_id: id, name, alive } = player;
          const me = id === view.your_player_id;
          const role = view.co_declarations.find((c) => c.player_id === id)?.claimed_role;
          const { x, y } = seats[i];
          const diameter = size * (1 + .065 * y / ry);
          const typing = view.phase === "discussion" && view.typing_player_ids?.includes(id);
          return (
            <button
              type="button" key={id} className="seat"
              aria-label={`${name}${me ? "（あなた）" : ""}・${alive ? "生存" : "死亡"}の詳細`}
              data-alive={alive} data-me={me} data-speaking={speaker === i}
              style={{ left: x, top: y, width: diameter, height: diameter }}
              onClick={() => onInspect(id)}
            >
              <Portrait playerId={id} className="seat-face" />
              <span className="seat-name">{name}</span>
              {!alive ? <span className="seat-status">†</span>
                : typing ? <span className="seat-status typing">•••</span>
                : role ? <span className="seat-status" title={ROLE_LABELS[role] + "CO"}>{ROLE_LABELS[role][0]}CO</span>
                : null}
            </button>
          );
        })}
        {from && latest ? (
          <button type="button" key={latest.message_id} className="table-speech"
            style={{ left: dx, top: dy, width: bubbleWidth }}
            onClick={() => onMessage(latest.message_id)}
            aria-label={`${players[speaker].name}の発言をチャットで開く`}>
            <i aria-hidden="true" style={{
              transform: `rotate(${Math.atan2(from.y - dy, from.x - dx)}rad)`,
              width: Math.hypot(from.x - dx, from.y - dy) - size * .61,
            }} />
            <span className="speech-body">
              <strong>{players[speaker].name}</strong>
              <span>{latest.content}</span>
            </span>
          </button>
        ) : (
          <div className="table-action" style={{ width: Math.min(360, rx * 1.25), maxHeight: ry * 1.24 }}>
            {children}
          </div>
        )}
      </div>
    </div>
  );
}
