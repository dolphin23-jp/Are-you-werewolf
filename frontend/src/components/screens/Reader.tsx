import { useMemo, useRef, useState } from "react";
import { ROLE_LABELS, type DebugView } from "../../api/types";
import { noteKey, readNote } from "../council/records";
import { Portrait } from "../council/Portrait";
import { replayFrames } from "./replayFrames";
import "./reader.css";

export function Reader({ game, me }: { game: DebugView; me?: string }) {
  const frames = useMemo(() => replayFrames(game), [game]);
  const [date, setDate] = useState("");
  const [who, setWho] = useState("");
  const [filter, setFilter] = useState("");
  const [query, setQuery] = useState("");
  const [large, setLarge] = useState(false);
  const key = "werewolf:reader:" + game.session_id;
  const [saved, setSaved] = useState<number[]>(() => {
    try {
      const items = JSON.parse(sessionStorage.getItem(key) ?? "[]");
      return Array.isArray(items) ? items.filter(Number.isInteger) : [];
    } catch {
      return [];
    }
  });
  function bookmark(i: number) {
    const next = saved.includes(i) ? saved.filter((x) => x !== i) : [...saved, i];
    setSaved(next);
    try {
      sessionStorage.setItem(key, JSON.stringify(next));
    } catch {
      /* Keep in memory. */
    }
  }
  const predictions =
    me && game.phase === "game_over"
      ? game.players.flatMap((p) => {
          const { mark } = readNote(noteKey({ session_id: game.session_id, your_player_id: me }, p.player_id));
          return mark ? [p.name + " · " + mark + " → " + ROLE_LABELS[p.role]] : [];
        })
      : [];
  const article = useRef<HTMLDivElement>(null);
  const rows = frames.map((f, i) => ({ ...f, i, day: f.chapter.match(/^\d+日目/)?.[0] ?? f.chapter }));
  const days = [...new Set(rows.map((r) => r.day))];
  const list = rows.filter(
    (r) =>
      (!date || r.day === date) &&
      (!who || who === r.speaker) &&
      (!filter ||
        (filter === "印" ? saved.includes(r.i) : filter === "記録" ? !r.speaker : r.channel === filter)) &&
      [r.title, ...r.lines, r.quote].join(" ").toLowerCase().includes(query.trim().toLowerCase()),
  );
  function top() {
    if (article.current) article.current.scrollTop = 0;
  }
  return (
    <div className="reader" data-large={large}>
      <div className="read-controls" onChange={top}>
        <select aria-label="読む日" value={date} onChange={(e) => setDate(e.target.value)}>
          <option value="">全日程</option>
          {days.map((d) => (
            <option key={d}>{d}</option>
          ))}
        </select>
        <select aria-label="記録の種類" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="">全記録</option>
          <option value="public">全体発言</option>
          <option value="wolf">人狼会話</option>
          <option value="freemason">共有会話</option>
          <option value="記録">投票・結果・夜行動</option>
          <option value="印">しおり</option>
        </select>
        <select aria-label="発言者" value={who} onChange={(e) => setWho(e.target.value)}>
          <option value="">全員</option>
          {game.players.map((p) => (
            <option key={p.player_id} value={p.player_id}>
              {p.name}
            </option>
          ))}
        </select>
        <input
          type="search"
          aria-label="対戦ログを検索"
          placeholder="発言・役職・名前を検索"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button aria-pressed={large} onClick={() => setLarge(!large)}>
          文字 {large ? "標準" : "拡大"}
        </button>
      </div>
      <div className="read-count">
        <span>
          {list.length} 件 · ★ しおり {saved.length}
        </span>
        <button
          onClick={() => {
            setDate("");
            setWho("");
            setFilter("");
            setQuery("");
            top();
          }}
        >
          絞り込み解除
        </button>
      </div>
      <div ref={article} tabIndex={0} className="read-body">
        {!!predictions.length && (
          <details>
            <summary>自分の推理と実際の役職</summary>
            {predictions.map((s) => (
              <p key={s}>{s}</p>
            ))}
          </details>
        )}
        {!list.length && <p>該当する記録がありません。</p>}
        {list.map((r, i) => (
          <div key={r.i}>
            {r.chapter !== list[i - 1]?.chapter && <h3>{r.chapter}</h3>}
            <article data-kind={r.channel ?? "event"}>
              <div>
                {r.speaker && <Portrait playerId={r.speaker} />}
                <b>{r.title}</b>
                <button
                  aria-label={r.title + "にしおり"}
                  aria-pressed={saved.includes(r.i)}
                  onClick={() => bookmark(r.i)}
                >
                  {saved.includes(r.i) ? "★" : "☆"}
                </button>
              </div>
              {r.quote && <blockquote>{r.quote}</blockquote>}
              {r.lines.map((line, j) => (
                <p key={j}>{line}</p>
              ))}
            </article>
          </div>
        ))}
        {date && date !== days.at(-1) && (
          <button
            onClick={() => {
              setDate(days[days.indexOf(date) + 1]);
              top();
            }}
          >
            次へ {days[days.indexOf(date) + 1]} ›
          </button>
        )}
      </div>
    </div>
  );
}
