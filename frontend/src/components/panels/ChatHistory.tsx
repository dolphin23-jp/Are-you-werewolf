import {deathNotice} from "../council/deathNotice";
import { Fragment } from "react";
import type { ChatChannel, ChatMessage, GameView } from "../../api/types";
import { playCue } from "../../sound/audio";
import { Portrait } from "../council/Portrait";
import { Sheet } from "../council/Sheet";
import { deathDay } from "../council/publicDay";
import { dayLabel, publicVerdict, type useBookmarks } from "./chatLog";

const MESSAGE_REFERENCE_RE = /(【m\d+(?:への回答)?】|\[m\d+\]|m\d+)/g;

function MessageBody({ content, onReference }: { content: string; onReference: (id: string) => void }) {
  return content.split(MESSAGE_REFERENCE_RE).map((part, index) => {
    const id = part.match(/m\d+/)?.[0];
    if (!id) return <Fragment key={index}>{part}</Fragment>;
    return (
      <button key={index} type="button" className="chat-message__reference" onClick={() => onReference(id)}>
        {part}
      </button>
    );
  });
}

interface HistoryProps {
  view: GameView;
  playerNames: Record<string, string>;
  tab: ChatChannel;
  today: number;
  days: number[];
  selectedDay: number | "all";
  filtered: boolean;
  messages: ChatMessage[];
  channelMessages: ChatMessage[];
  highlightedId: string | null;
  arrival?: { id: string; kind: string };
  bookmarks: ReturnType<typeof useBookmarks>;
  comparison: string[];
  canWrite: boolean;
  onCompare: (id: string) => void;
  onReference: (id: string) => void;
  onAuthor: (id: string) => void;
  onReply: (message: ChatMessage) => void;
}

function Morning({ view, day }: { view: GameView; day: number }) {
  const deaths = view.players.filter((p) => p.death_cause !== "executed" && deathDay(p) === day);
  const victims = deaths.filter((p) => p.death_cause !== "first_victim");
  return <>
    {deaths.filter((p) => p.death_cause === "first_victim").map((p) =>
      <p className="system-message" key={p.player_id}>初日犠牲者（{p.name}）が死亡しました</p>)}
    {victims.map(p=><p key={p.player_id} className="system-message">{deathNotice(view,p)}</p>)}
    {day > 1 && !deaths.length &&
      <p className="system-message">昨夜は誰も死体となって発見されませんでした</p>}
  </>;
}

export function ChatHistory({
  view, playerNames, tab, today, days, selectedDay, filtered, messages, channelMessages,
  highlightedId, arrival, bookmarks, comparison, canWrite, onCompare, onReference, onAuthor, onReply,
}: HistoryProps) {
  const publicEvents = tab === "public" && !filtered;
  const notice = tab === "public" && view.mock_notice;
  // Resolve quoted messages strictly inside this channel, including older days.
  const sources = new Map(channelMessages.map((m) => [m.message_id, m]));
  const groups = new Map<number, ChatMessage[]>();
  for (const m of messages) {
    if (!groups.has(m.day)) groups.set(m.day, []);
    groups.get(m.day)!.push(m);
  }
  return <>
    {(selectedDay === "all" ? days : [selectedDay]).map((day) => {
      const entries = groups.get(day) ?? [];
      if (!entries.length && !publicEvents) return null;
      return <Fragment key={day}>
        {selectedDay === "all" && <div className="chat-day-separator">{dayLabel(day)}</div>}
        {publicEvents && <Morning view={view} day={day} />}
        {entries.map((m, index) => {
          const id = m.message_id;
          const source = m.reply_to ? sources.get(m.reply_to) : undefined;
          const grouped = entries[index - 1]?.author_id === m.author_id && !m.reply_to;
          const role = view.co_declarations.find((c) => c.player_id === m.author_id)?.claimed_role;
          const verdict = publicVerdict(view, m.author_id);
          const color = verdict === "白判定" ? "white" : verdict === "黒判定" ? "black" : "gray";
          const saved = bookmarks.has(m);
          const comparing = comparison.includes(id);
          const past = m.day < today;
          return (
            <div key={id} id={`chat-${id}`} data-arrival={arrival?.id === id ? arrival.kind : undefined}
              className={[
                "chat-message",
                m.author_id === view.your_player_id ? "chat-message--you" : "",
                grouped ? "chat-message--grouped" : "",
                highlightedId === id ? "chat-message--highlighted" : "",
              ].filter(Boolean).join(" ")}
            >
              <div className="chat-message__author-column">
                {!grouped && <>
                  <button className={`chat-message__author player-name--${role ?? color}`}
                    onClick={() => onAuthor(m.author_id)}>
                    <Portrait playerId={m.author_id} className="chat-dock__portrait" />
                    {playerNames[m.author_id] ?? m.author_id}
                  </button>
                  {verdict && <small className="chat-message__verdict">{verdict}</small>}
                </>}
              </div>
              <div className="chat-message__content">
                {source && (
                  <button type="button" className="chat-message__quote" onClick={() => onReference(source.message_id)}>
                    <strong>
                      {source.day !== m.day && `${dayLabel(source.day)} · `}
                      {playerNames[source.author_id] ?? source.author_id}
                    </strong>
                    <span>{source.content.slice(0, 160)}</span>
                  </button>
                )}
                {m.references?.some((ref) => sources.has(ref)) && (
                  <div className="chat-message__references">
                    同時返信
                    {m.references.filter((ref) => sources.has(ref)).map((ref) => (
                      <button key={ref} type="button" onClick={() => onReference(ref)}>[{ref}]</button>
                    ))}
                  </div>
                )}
                <span className="chat-message__body">
                  <MessageBody content={m.content} onReference={onReference} />
                </span>
                {notice && notice.message_id === id &&
                  <small className="claim-feedback" role="status">手帳に反映&#x3000;{notice.text}</small>}
                <div className="chat-message__actions">
                  <button type="button" aria-pressed={saved} onClick={() => {
                    bookmarks.toggle(m);
                    if (!saved) playCue("bookmark");
                  }}
                    aria-label={`${id}をお気に入り${saved ? "から外す" : "に追加"}`} title="お気に入り">
                    {saved ? "★" : "☆"}
                  </button>
                  <button type="button" aria-pressed={comparing} onClick={() => onCompare(id)}
                    aria-label={`${id}を比較${comparing ? "から外す" : "に追加"}`}
                    disabled={comparison.length === 2 && !comparing}>
                    {comparing ? "比較中" : "比較"}
                  </button>
                  {canWrite && <button type="button" className="chat-message__reply-button"
                    onClick={() => onReply(m)} aria-label={past ? `${id}を今日に引用` : `${id}に返信`}>
                    {past ? "今日に引用" : "返信"}
                  </button>}
                </div>
              </div>
            </div>
          );
        })}
        {publicEvents && view.players.filter((p) => p.death_day === day && p.death_cause === "executed")
          .map((p) => <p className="system-message" key={p.player_id}>
            {deathNotice(view,p)}
          </p>)}
      </Fragment>;
    })}
    {messages.length === 0 &&
      <p className="chat-panel__empty">{filtered ? "条件に合う発言はありません" : "まだ発言はありません"}</p>}
  </>;
}

export function ChatComparison({ messages, names, onDismiss, onRemove }: {
  messages: ChatMessage[];
  names: Record<string, string>;
  onDismiss: () => void;
  onRemove: (id: string) => void;
}) {
  return (
    <div onKeyDown={(e) => { if (e.key === "Escape") e.stopPropagation(); }}>
      <Sheet title="発言を比較" onDismiss={onDismiss}>
        {messages.map((m) =>
          <section className="chat-comparison" key={m.message_id}>
            <div>
              <strong>{dayLabel(m.day)} · {names[m.author_id] ?? m.author_id}</strong>
              <button type="button" onClick={() => onRemove(m.message_id)}>外す</button>
            </div>
            <p>{m.content}</p>
          </section>)}
      </Sheet>
    </div>
  );
}
