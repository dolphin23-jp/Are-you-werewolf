import {deathNotice} from "./deathNotice";
import { useLayoutEffect, useRef, useState } from "react";
import { ROLE_LABELS, type GameView } from "../../api/types";
import { Portrait } from "./Portrait";
import { deathBadge, deathLabel, noteKey, readNote } from "./records";
import { displayDay } from "./publicDay";
import { seating } from "./seating";
import { ballot, layers, choices, readings, social, type Layer } from "./mapData";
import { Lines } from "./MapLines";
import { Clock } from "./Clock";
import { privateRecords } from "./intelRecords";

export type Snapshot = { view: GameView; marks: Record<string, string>; title: string };

export function Board({
  entries,
  initial,
  selected,
  mark,
  inspect,
  message,
}: {
  entries: Snapshot[];
  initial: Layer;
  selected?: string;
  mark: (id: string, value: string) => void;
  inspect: (id: string) => void;
  message: (id: string) => void;
}) {
  const [mode, setMode] = useState(initial);
  const [focus, setFocus] = useState(selected ?? "");
  const [when, setWhen] = useState(-1);
  const [round, setRound] = useState(0);
  const [compare, setCompare] = useState(false);
  const [paused, pause] = useState(false);
  const [skip, finish] = useState(false);
  const [run, replay] = useState(0);
  const [opacity, fade] = useState(0.92);
  const [speed, pace] = useState(110);
  const [zoom, scale] = useState(1);
  const touch = useRef({ dist: 0, zoom: 1, x: 0, y: 0 });
  const area = useRef<HTMLDivElement>(null);
  const [box, resize] = useState([360, 410]);
  useLayoutEffect(() => {
    if (!area.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([r]) => resize([r.contentRect.width, r.contentRect.height]));
    ro.observe(area.current);
    return () => ro.disconnect();
  }, []);
  const live = entries.at(-1)!;
  const snap = entries[when] ?? live;
  const v = snap.view;
  const people = [...v.players].sort(
    (a, b) => Number(b.player_id === v.your_player_id) - Number(a.player_id === v.your_player_id),
  );
  const { seats, size } = seating(box[0] * zoom - 14, box[1] * zoom - 16, people.length);
  const points = Object.fromEntries(people.map((p, i) => [p.player_id, seats[i]]));
  const name = (id: string) => people.find((p) => p.player_id === id)?.name ?? id;
  const day = Math.max(0, ...v.vote_history.map((x) => x.day));
  const rounds = [...new Set(v.vote_history.filter((x) => x.day === day).map((x) => x.round))];
  const nth = round || Math.max(1, ...rounds);
  const votes = ballot(v, day, nth, compare);
  const links = social(v);
  const involving = people
    .filter((p) => p.player_id !== focus)
    .map((p) => {
      const mine = v.vote_history.filter((b) => b.voter_id === focus);
      const other = v.vote_history.filter((b) => b.voter_id === p.player_id);
      const same = mine.filter((a) =>
        other.some((b) => a.day === b.day && a.round === b.round && a.target_id === b.target_id),
      ).length;
      const mutual = mine.some((a) => a.target_id === p.player_id) && other.some((b) => b.target_id === focus);
      const none =
        mine.length &&
        other.length &&
        !mine.some((a) => a.target_id === p.player_id) &&
        !other.some((b) => b.target_id === focus);
      return { name: p.name, same, mutual, none };
    });
  const reports = readings(v, false);
  const personal = readings(v, true);
  const edges =
    mode === "投票"
      ? votes
      : mode === "関係"
        ? links
        : mode === "占い"
          ? reports
          : mode === "夜行動"
            ? personal
            : [];
  const shown = edges.filter((e) => !focus || e.from === focus || e.to === focus);
  const count = (id: string) => votes.filter((x) => x.to === id && !x.old).length;
  const max = Math.max(...people.map((p) => count(p.player_id)));
  const marked = (id: string) => snap.marks[noteKey(v, id)] ?? (when < 0 ? readNote(noteKey(v, id)).mark : "");
  const wolves = people.filter((p) => marked(p.player_id) === "狼予想").length;
  const claims = v.co_declarations;
  const alive = people.filter((p) => p.alive);
  const grey = alive.filter(
    (p) =>
      !claims.some((c) => c.player_id === p.player_id) &&
      !(v.public_result_claims ?? []).some((c) => c.result_type === "seer" && c.target_id === p.player_id),
  );
  function restart() {
    replay((x) => x + 1);
    pause(false);
    finish(false);
  }
  function change(layer: Layer) {
    setMode(layer);
    restart();
  }
  const focusPlayer = people.find((p) => p.player_id === focus);
  const records = v.public_chat.filter(
    (m) => m.channel === "public" && m.day === displayDay(v) && (!focus || m.author_id === focus),
  );
  const alerts: string[] = [];
  for (const p of people) {
    const id = p.player_id;
    const declared = links.filter((e) => e.from === id && e.label.startsWith(day + "日 投票宣言")).at(-1);
    if (
      declared &&
      v.vote_history.some(
        (b) => b.day === day && b.round === 1 && b.voter_id === id && b.target_id !== declared.to,
      )
    )
      alerts.push(p.name + "の投票宣言と初回票が異なります");
    const co =
      v.speech_events?.filter(
        (e) => e.actor_id === id && e.role && ["role_claim", "role_switch"].includes(e.event_type),
      ) ?? [];
    if (new Set(co.map((e) => e.role)).size > 1) alerts.push(p.name + "のCO変更");
    const results = (v.public_result_claims ?? []).filter((c) => c.target_id === id && c.result_type === "seer");
    if (new Set(results.map((c) => c.is_werewolf)).size > 1) alerts.push(p.name + "に白黒両方の占い申告");
  }
  return (
    <div className="inquiry">
      <nav>
        {layers.map((l) => (
          <button key={l} aria-pressed={l === mode} onClick={() => change(l)}>
            {l}
          </button>
        ))}
      </nav>
      <div className="map-time">
        <select
          aria-label="盤面の時点"
          value={when}
          onChange={(e) => {
            setWhen(+e.target.value);
            setRound(0);
            restart();
          }}
        >
          <option value={-1}>現在 · {live.title}</option>
          {entries.slice(0, -1).map((s, i) => (
            <option value={i} key={i}>
              {s.title}
            </option>
          ))}
        </select>
        <Clock view={live.view} />
        <button aria-label="縮小" onClick={() => scale(Math.max(1, zoom - 0.3))}>
          −
        </button>
        <button aria-label="拡大" onClick={() => scale(Math.min(2, zoom + 0.3))}>
          ＋
        </button>
      </div>
      <div
        className="map-area"
        ref={area}
        onTouchStart={(e) => {
          const [a, b] = Array.from(e.touches);
          touch.current = {
            x: a.clientX,
            y: a.clientY,
            zoom,
            dist: b ? Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) : 0,
          };
        }}
        onTouchMove={(e) => {
          const [a, b] = Array.from(e.touches);
          const t = touch.current;
          if (b && t.dist)
            scale(
              Math.min(
                2,
                Math.max(1, (t.zoom * Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)) / t.dist),
              ),
            );
        }}
        onTouchEnd={(e) => {
          const t = touch.current,
            a = e.changedTouches[0],
            dx = a.clientX - t.x;
          if (!t.dist && zoom === 1 && Math.abs(dx) > 65 && Math.abs(a.clientY - t.y) < 35)
            change(layers[(layers.indexOf(mode) + (dx < 0 ? 1 : layers.length - 1)) % layers.length]);
        }}
      >
        <div style={{ position: "relative", width: zoom * 100 + "%", height: zoom * 100 + "%" }}>
          <div className="table-origin">
            <div
              className="table-wood"
              style={{ width: box[0] * zoom - size - 18, height: box[1] * zoom - size - 30 }}
            />
            <Lines
              key={run}
              points={points}
              size={size}
              edges={shown}
              paused={paused}
              skip={skip}
              opacity={opacity}
              pace={speed}
            />
            {!shown.length && (
              <div className="map-summary">
                <strong>生存 {alive.length}人</strong>
                占CO {claims.filter((c) => c.claimed_role === "seer").length} · 霊CO{" "}
                {claims.filter((c) => c.claimed_role === "medium").length}
                <br />
                完全グレー {grey.length}人<br />
                吊り目安 {Math.max(0, Math.floor((alive.length - 1) / 2))}回
                {mode === "推理" && (
                  <p>
                    狼予想 {wolves}人{people.length === 17 && wolves > 3 ? " ⚠" : ""}
                  </p>
                )}
              </div>
            )}
            {people.map(({ player_id: id, name: n, alive: living }, i) => {
              const co = claims.find((c) => c.player_id === id);
              const rows = shown.filter((e) => e.to === id && !e.old);
              const white = rows.some((r) => r.label.includes("○")),
                black = rows.some((r) => r.label.includes("●"));
              const badge =
                mode === "投票" && count(id)
                  ? count(id) + "票"
                  : mode === "推理"
                    ? marked(id)
                    : white && black
                      ? "◐"
                      : black
                        ? "●黒"
                        : white
                          ? "○白"
                          : mode === "関係" && rows.length
                            ? rows.length + "件"
                            : mode === "夜行動" && rows.length
                              ? rows[0].label.split(" ").at(-1)
                              : !living
                                ? deathBadge(people[i])
                                : co
                                  ? ROLE_LABELS[co.claimed_role][0] + "CO"
                                  : "";
              return (
                <button
                  key={id}
                  className="map-person"
                  data-top={mode === "投票" && max > 0 && count(id) === max}
                  data-dead={!living}
                  aria-pressed={focus === id}
                  aria-label={n + " " + badge}
                  style={{ left: seats[i].x, top: seats[i].y, width: size, height: size }}
                  onClick={() => setFocus(id === focus ? "" : id)}
                  onDoubleClick={() => {
                    setFocus(id);
                    if (when < 0) inspect(id);
                  }}
                >
                  <Portrait playerId={id} />
                  <span>{n}</span>
                  {badge && (
                    <b style={{ left: seats[i].x < 0 ? "30%" : "70%", top: seats[i].y > 0 ? "-6px" : "0" }}>
                      {badge}
                    </b>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      </div>
      <div className="map-info">
        {mode === "投票" && !!day && (
          <div>
            {day}日目{" "}
            {rounds.map((r) => (
              <button
                key={r}
                aria-pressed={r === nth}
                onClick={() => {
                  setRound(r);
                  restart();
                }}
              >
                {r === 1 ? "初回" : "決選 " + r}
              </button>
            ))}
            {nth > 1 && (
              <button aria-pressed={compare} onClick={() => setCompare(!compare)}>
                前票を点線で表示
              </button>
            )}
            <p>金は自分、赤は最多、橙は票替え</p>
          </div>
        )}
        {focusPlayer ? (
          <div>
            <button onClick={() => setFocus("")}>全員に戻す</button>
            <button onClick={() => inspect(focus)} disabled={when >= 0}>
              {name(focus)} · {deathLabel(focusPlayer)} ›
            </button>
          </div>
        ) : (
          <p>人物をタップで絞り込み · 左右スワイプで切替</p>
        )}
        {mode === "推理" && (
          <div>
            {when >= 0 ? (
              "過去の印は閲覧専用です"
            ) : focus ? (
              choices.map((c) => (
                <button
                  key={c}
                  aria-pressed={marked(focus) === c}
                  onClick={() => mark(focus, marked(focus) === c ? "" : c)}
                >
                  {c}
                </button>
              ))
            ) : (
              <button
                onClick={() => {
                  if (window.confirm("全員の印を解除しますか？")) people.forEach((p) => mark(p.player_id, ""));
                }}
              >
                印を一括解除
              </button>
            )}
            <p>完全グレー {grey.map((p) => p.name).join("、") || "なし"}</p>
          </div>
        )}
        {mode === "関係" && focus && (
          <details open>
            <summary>投票の重なり（決選含む）</summary>
            <p>
              相互投票あり{" "}
              {involving
                .filter((x) => x.mutual)
                .map((x) => x.name)
                .join("、") || "なし"}
            </p>
            <p>
              互いに投票なし{" "}
              {involving
                .filter((x) => x.none)
                .map((x) => x.name)
                .join("、") || "なし"}
            </p>
            <p>
              同じ投票先{" "}
              {involving
                .filter((x) => x.same)
                .sort((a, b) => b.same - a.same)
                .map((x) => x.name + " " + x.same + "回")
                .join("、") || "なし"}
            </p>
          </details>
        )}
        {mode === "履歴" && (
          <>
            <p>各時点で確認できた記録を表示します。</p>
            {people
              .filter((p) => !p.alive && (!focus || focus === p.player_id))
              .map((p) => (
                <p key={p.player_id}>
                  {deathLabel(p)} · {deathNotice(v,p)}
                </p>
              ))}
            {records.map((m) => (
              <p key={m.message_id}>
                <b>{name(m.author_id)}</b> {m.content}
              </p>
            ))}
          </>
        )}
        {mode === "夜行動" && v.counsel?.avoid.map((id) => <p key={id}>回避希望 × {name(id)}</p>)}
        {mode === "夜行動" && (
          <p>
            自分限定 · {v.your_role && ROLE_LABELS[v.your_role]} {privateRecords(v).length}件
          </p>
        )}
        {mode === "占い" && <p>公開された占い・霊媒の申告です。◐ は判定の食い違い。</p>}
        {!shown.length && mode !== "推理" && mode !== "履歴" && <p>該当する記録はありません。</p>}
        {!!shown.length && (
          <div>
            <button onClick={restart}>再生</button>
            <button onClick={() => pause(!paused)} disabled={skip}>
              {paused ? "線を再開" : "線を停止"}
            </button>
            <button
              onClick={() => {
                finish(true);
                pause(false);
              }}
            >
              全表示
            </button>
            <details>
              <summary>線の調整</summary>
              濃さ{" "}
              <input
                aria-label="線の濃さ"
                type="range"
                min=".25"
                max="1"
                step=".05"
                value={opacity}
                onChange={(e) => fade(+e.target.value)}
              />
              間隔{" "}
              <input
                aria-label="線の間隔"
                type="range"
                min="0"
                max="450"
                value={speed}
                onChange={(e) => {
                  pace(+e.target.value);
                  restart();
                }}
              />
            </details>
          </div>
        )}
        {alerts.map((a) => (
          <p key={a} className="map-notice">
            ◇ {a}
          </p>
        ))}
        {shown.map((e, i) => (
          <button
            className="map-link"
            key={i}
            style={{ borderLeftColor: e.color }}
            onClick={() => (e.source && when < 0 ? message(e.source) : setFocus(e.from))}
          >
            {name(e.from)} → {name(e.to)} {e.label}
            {e.source && when < 0 ? " ›" : ""}
          </button>
        ))}
      </div>
    </div>
  );
}
