import {deathNotice} from "./deathNotice";
import {choices} from "./mapData";
import { useState } from "react";
import { ROLE_LABELS, type VoteRecordEntry } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { Portrait } from "./Portrait";
import { crew, actionName, privateRecords, publicReport, recordTime } from "./intelRecords";
import { displayDay } from "./publicDay";
import { Lock, Outcome } from "./TableIntel";
import { targetAction } from "./targetAction";
import { type Note, readNote, noteKey, deathLabel } from "./records";
import { PlayerTimeline } from "./PlayerTimeline";
import "./PlayerDetails.css";

interface PlayerDetailsProps {
  playerId: string;
  onFilter: (id: string) => void;
  onMessage?: (id: string) => void;
  onMark?: (key: string, mark: string) => void;
  onPropose?: (id: string) => void;
  onTarget: (id: string) => void;
}

const targetLabels = {
  vote: "投票先に選ぶ",
  divine: "占い先に選ぶ",
  guard: "護衛先に選ぶ",
  attack: "襲撃先に選ぶ",
};

function PrivateNote({ storageKey, onMark }: { storageKey: string; onMark?: (key: string, mark: string) => void }) {
  const [note, setNote] = useState(() => readNote(storageKey));
  const [failed, setFailed] = useState(false);

  function update(next: Note) {
    setNote(next);
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(next));
      if (next.mark !== note.mark) onMark?.(storageKey, next.mark);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }

  return (
    <section>
      <h4>自分用メモ</h4>
      <div className="player-details__buttons">
        {choices.map((mark) => (
          <button
            type="button"
            key={mark}
            aria-pressed={note.mark === mark}
            onClick={() => update({ ...note, mark: note.mark === mark ? "" : mark })}
          >
            {mark}
          </button>
        ))}
      </div>
      <textarea
        rows={2}
        maxLength={1000}
        value={note.text}
        aria-label="自分用メモ"
        placeholder="気づいたことを記録…"
        onChange={(event) => update({ ...note, text: event.target.value })}
      />
      {failed && <small role="alert">このブラウザではメモを保存できません。</small>}
    </section>
  );
}

function voteRounds(votes: VoteRecordEntry[], playerId: string) {
  const rounds = new Map<string, { target?: string; voters: string[] }>();
  for (const vote of votes) {
    if (vote.target_id !== playerId && vote.voter_id !== playerId) continue;
    const key = `${vote.day}日目 · ${vote.round}回目`;
    const round = rounds.get(key) ?? { voters: [] as string[] };
    if (vote.voter_id === playerId) round.target = vote.target_id;
    if (vote.target_id === playerId) round.voters.push(vote.voter_id);
    rounds.set(key, round);
  }
  return [...rounds].reverse();
}

export function PlayerDetails({ playerId, onFilter, onTarget, onMark, onMessage, onPropose }: PlayerDetailsProps) {
  const [history, setHistory] = useState(false);
  const view = useGameStore((s) => s.view);
  const player = view?.players.find((p) => p.player_id === playerId);
  if (!view || !player) return null;

  const name = (id: string) => view.players.find((p) => p.player_id === id)?.name ?? id;
  const action = targetAction(view);
  const declaration = view.co_declarations.find((c) => c.player_id === playerId);
  const results = (view.public_result_claims ?? []).filter(
    (claim) => claim.target_id === playerId || claim.claimant_id === playerId,
  );
  const partners = view.freemason_partner_claims.filter(
    (c) => c.claimant_id === playerId || c.partner_id === playerId,
  );
  const messages = view.public_chat.filter((m) => m.author_id === playerId);
  const votes = voteRounds(view.vote_history, playerId);
  const storageKey = noteKey(view, playerId);
  const status = deathLabel(player);
  const team = crew(view, playerId);
  const wolf = view.your_role === "werewolf";
  const privateRows = privateRecords(view).filter(r => r.target === playerId || r.actor === playerId);
  const canPropose = wolf && displayDay(view) > 0 && !view.night_resolving && player.alive &&
    !team && view.players.some(p => p.player_id === view.your_player_id && p.alive);

  return (
    <article className="player-details">
      <div className="player-details__profile">
        <Portrait playerId={playerId} className="player-details__portrait" />
        <div>
          <h3>{player.name}{playerId === view.your_player_id && "（あなた）"}</h3>
          {team && <div className="profile-team"><Lock />{playerId !== view.your_player_id && wolf && "仲間の"}{team}</div>}
          <span>{status} · {declaration ? `${ROLE_LABELS[declaration.claimed_role]}CO` : "COなし"}</span>
        </div>
      </div>
      <div className="player-details__buttons">
        <button type="button" onClick={() => onFilter(playerId)}>
          発言を見る（{messages.length}）
        </button>
        <button type="button" aria-pressed={history} onClick={() => setHistory(!history)}>
          {history ? "概要に戻る" : "人物別年表"}
        </button>
        {action?.candidates.some((p) => p.player_id === playerId) && (
          <button type="button" className="player-details__target" onClick={() => onTarget(playerId)}>
            {targetLabels[action.kind]}
          </button>
        )}
        {canPropose && onPropose && <button type="button" onClick={() => onPropose(playerId)}>襲撃候補を相談</button>}
      </div>
      {history ? <PlayerTimeline view={view} player={player} onMessage={onMessage} /> : <>
        {privateRows.length > 0 && <section className="profile-intel">
          <h4><Lock />{wolf ? "人狼限定" : "自分の記録"}</h4>
          {privateRows.map((r, i) => <p key={i}>
            {recordTime(r)}&#x3000;{name(r.actor)} {r.black !== undefined && actionName[r.kind]} → {name(r.target)}
            <Outcome row={r} />
          </p>)}
        </section>}
        {!player.alive&&<p className="system-message">{deathNotice(view,player)}</p>}
        {messages.length > 0 && (
          <section>
            <h4>{player.alive ? "直近の発言" : "最後の発言"}</h4>
            <p className="player-details__quote">{messages.at(-1)?.content}</p>
          </section>
        )}
        {(results.length > 0 || partners.length > 0) && (
          <section>
            <h4>公開された申告</h4>
            {results.map((claim, index) => {
              const row = publicReport(view, claim);
              const source = row.source;
              return <div className="profile-report" key={index}>
                <small>{recordTime(row)}{row.night != null && " · " + claim.day + "日目に報告"}</small>
                <p>{name(row.actor)}（{actionName[row.kind]}）→ {name(row.target)} {row.black ? "● 黒" : "○ 白"}</p>
                {source && onMessage && <button type="button" className="source-link" onClick={() => onMessage(source)}>発言へ ↗</button>}
              </div>;
            })}
            {partners.map((claim, index) => (
              <p key={index}>
                {name(claim.claimant_id)} の共有相方 {name(claim.partner_id)}
                （{claim.confirmed ? "確認済み" : "確認待ち"}）
              </p>
            ))}
          </section>
        )}
        <PrivateNote key={storageKey} storageKey={storageKey} onMark={onMark} />
        <section>
          <h4>投票履歴</h4>
          {votes.length === 0 && <p>まだ投票記録はありません</p>}
          {votes.map(([round, { target, voters }]) => (
            <div key={round} className="player-details__vote">
              <small>{round}</small>
              <p>投票先 {target ? name(target) : "なし"}</p>
              <p>得票 {voters.length}票 {voters.map(name).join("、")}</p>
            </div>
          ))}
        </section>
      </>}
    </article>
  );
}
