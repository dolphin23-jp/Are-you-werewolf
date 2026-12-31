import { useState } from "react";
import { PHASE_LABELS, ROLE_DEFINITIONS_JA, ROLE_LABELS, type ChatMessage, type GameView } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { deathDay, displayDay } from "../council/publicDay";
import "./roleRecords.css";

type NameOf = (id: string) => string;

function PrivateNote({ storageKey, label }: { storageKey: string; label: string }) {
  const [note, setNote] = useState(() => {
    try {
      return sessionStorage.getItem(storageKey) ?? "";
    } catch {
      return "";
    }
  });
  const [failed, setFailed] = useState(false);

  function update(value: string) {
    setNote(value);
    try {
      if (value) sessionStorage.setItem(storageKey, value);
      else sessionStorage.removeItem(storageKey);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }

  return (
    <label className="night-note">
      <span>推理メモ</span>
      <textarea
        aria-label={label + "の推理メモ"}
        placeholder="気になった発言や投票理由を記録"
        rows={note ? 3 : 1}
        value={note}
        onChange={(e) => update(e.target.value)}
      />
      {failed && <small role="status">このタブではメモを保存できません。閉じると消えます。</small>}
    </label>
  );
}

function PrivateLog({ messages, nameOf, expanded }: {
  messages: ChatMessage[];
  nameOf: NameOf;
  expanded: boolean;
}) {
  if (!messages.length) return null;
  return (
    <details className="night-talk" open={expanded}>
      <summary>{messages[0].channel === "wolf" ? "人狼の会話" : "相方との会話"} {messages.length}件</summary>
      <ol>
        {messages.map((message) => (
          <li key={message.message_id}>
            <strong>{nameOf(message.author_id)}</strong>
            {message.phase && <small>{PHASE_LABELS[message.phase]}</small>}
            {message.reply_to && message.quote && <blockquote>{message.quote}</blockquote>}
            <p>{message.content}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}

function ActionRecord({ view, day, resolved, nameOf }: {
  view: GameView;
  day: number;
  resolved: boolean;
  nameOf: NameOf;
}) {
  const me = view.your_player_id;
  const sameNight = (record: { day: number }) => record.day === day;
  if (view.your_role === "werewolf") {
    if (!day) return <><dt>襲撃</dt><dd>初夜はなし</dd></>;
    const candidates = view.your_pack_candidates?.filter(sameNight) ?? [];
    const attack = resolved && view.your_pack_attacks?.find(sameNight);
    return (
      <>
        <dt>襲撃候補</dt>
        <dd>
          {candidates.length ? candidates.map((c) => (
            <div key={c.wolf_id}>{nameOf(c.target_id)}<small>（{nameOf(c.wolf_id)}の提案）</small></div>
          )) : "提案なし"}
        </dd>
        <dt>実際の襲撃先</dt>
        <dd>{attack ? <>{nameOf(attack.target_id)}<small>（実行 {nameOf(attack.wolf_id)}）</small></> :
          resolved ? "記録なし" : "未確定"}</dd>
      </>
    );
  }

  if (!resolved) return null;
  if (view.your_role === "hunter") {
    const guard = view.your_guard_records?.find((r) => sameNight(r) && r.hunter_id === me);
    return <><dt>護衛先</dt><dd>{guard ? nameOf(guard.target_id) : day ? "記録なし" : "初夜はなし"}</dd></>;
  }
  if (view.your_role !== "seer" && view.your_role !== "medium") return null;
  const seer = view.your_role === "seer";
  const result = seer
    ? view.your_divine_results.find((r) => sameNight(r) && r.seer_id === me)
    : view.your_medium_results.find((r) => sameNight(r) && r.medium_id === me);
  return (
    <>
      <dt>{seer ? "占い結果" : "霊媒結果"}</dt>
      <dd>
        {result ? (
          <>
            {seer ? "" : "処刑された"}{nameOf(result.target_id)}
            <strong className={result.is_werewolf ? "night-black" : "night-white"}>
              {result.is_werewolf ? "● 黒（人狼）" : "○ 白（人狼ではない）"}
            </strong>
          </>
        ) : day ? "記録なし" : seer ? "占いを見送り" : "初夜はなし"}
      </dd>
    </>
  );
}

export function RolePanel() {
  const view = useGameStore((s) => s.view);
  if (!view?.your_role) return null;

  const role = view.your_role;
  const me = view.players.find((p) => p.player_id === view.your_player_id);
  const nameOf = (id: string) => view.players.find((p) => p.player_id === id)?.name ?? id;
  const channel = role === "werewolf" ? "wolf" : role === "freemason" ? "freemason" : null;
  const chat = view.private_chat.filter((m) => m.channel === channel);
  // The day counter increments at discussion, after the dawn announcement.
  const messageDay = (m: ChatMessage) => m.phase ? displayDay({ day: m.day, phase: m.phase }) : m.day;
  const last = view.last_resolved_night === undefined ? displayDay(view) - 1 : view.last_resolved_night ?? -1;
  const latest = chat.reduce((n, m) => Math.max(n, messageDay(m)), view.day);
  const days = Array.from({ length: latest + 1 }, (_, i) => latest - i);
  const isWolf = role === "werewolf";

  return (
    <div className="role-panel">
      <div className="night-role">
        <h3>{ROLE_LABELS[role]}{isWolf && me?.alive && view.is_alpha_wolf && "（アルファ）"}</h3>
        <p>{ROLE_DEFINITIONS_JA[role]}</p>
        {channel && view.allies.length > 0 && (
          <p>{isWolf ? "仲間" : "相方"} <strong>{view.allies.map(nameOf).join("、")}</strong></p>
        )}
        {isWolf && view.alpha_wolf_id && !view.is_alpha_wolf && <p>アルファ&#x3000;{nameOf(view.alpha_wolf_id)}</p>}
        {isWolf && me?.alive && view.phase !== "game_over" && <p>
          {displayDay(view) === 0 ? "初夜は襲撃がありません。仲間と作戦を相談できます。" :
            "人狼チャットで「襲撃先：名前」と提案できます。最終決定はアルファが行います。"}
        </p>}
      </div>
      <p className="night-privacy">推理メモはこのタブだけに保存されます。</p>
      {days.map((day) => {
        const resolved = day <= last;
        const ended = !resolved && view.phase === "game_over";
        const isNight = !resolved && view.phase === "night";
        const label = !day ? "初夜" : day + "日目" + (resolved || isNight ? "の夜" : "");
        const key = ["werewolf", "night", view.session_id, view.your_player_id, day].join(":");
        const votes = view.vote_history.filter((v) => v.day === day && v.voter_id === view.your_player_id);
        const deaths = view.players.filter((p) => deathDay(p) === day + 1 && p.death_cause !== "executed");
        const aliveAtNight = me && (me.alive || (deathDay(me) ?? -1) > day);
        return (
          <section className="night-record" aria-label={label} key={key}>
            <h4>
              {label}
              {!resolved && <small>{ended ? "投票で終了" : isNight ? "進行中" : "今夜の準備"}</small>}
            </h4>
            <dl>
              {votes.length > 0 && (
                <>
                  <dt>自分の投票</dt>
                  <dd>{votes.map((v) => v.round + "回目 " + nameOf(v.target_id)).join(" ／ ")}</dd>
                </>
              )}
              {!ended && (aliveAtNight || isWolf) && (
                <ActionRecord view={view} day={day} resolved={resolved} nameOf={nameOf} />
              )}
              {resolved && (
                <>
                  <dt>{day + 1}日目の朝</dt>
                  <dd>{deaths.length ? "犠牲者　" + deaths.map((p) =>
                    p.name + (p.death_cause === "first_victim" ? "（初日犠牲者）" : "")
                  ).join("、") : "犠牲者なし"}</dd>
                </>
              )}
            </dl>
            <PrivateLog messages={chat.filter((m) => messageDay(m) === day)} nameOf={nameOf} expanded={day >= last} />
            <PrivateNote storageKey={key} label={label} />
          </section>
        );
      })}
    </div>
  );
}
