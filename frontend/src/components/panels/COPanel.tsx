import { useRef, useState, type ReactNode } from "react";
import { sendChat } from "../../api/client";
import { ROLE_LABELS, type GameView, type PublicResultClaimRecord as Claim } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { Portrait } from "../council/Portrait";
import { deathDay, displayDay } from "../council/publicDay";
import "./notebook.css";

interface NotebookProps {
  onMessage: (id: string) => void;
  onInspect?: (id: string) => void;
  relationships?: ReactNode;
}

interface Book extends NotebookProps {
  view: GameView;
  name: (id: string) => string;
  days: number[];
  source: (id: string | undefined, author: string) => string | undefined;
  retract: (content: string, label: string) => ReactNode;
}

function Person({ book, id, compact = false }: { book: Book; id: string; compact?: boolean }) {
  const label = <>{!compact && <Portrait playerId={id} />}<span>{book.name(id)}</span></>;
  if (!book.onInspect) return <span className="nb-person">{label}</span>;
  return <button type="button" className="nb-person" onClick={() => book.onInspect?.(id)}
    aria-label={book.name(id) + "の記録"}>{label}</button>;
}

function Verdict({ claim }: { claim: Claim }) {
  return <span className="nb-verdict" data-black={claim.is_werewolf}>{claim.is_werewolf ? "黒" : "白"}</span>;
}

function subjectTime(c: Claim) {
  if (c.referenced_day == null) return "";
  if (c.result_type === "medium") return c.referenced_day + "日目の処刑";
  return c.referenced_day === 0 ? "初夜" : c.referenced_day + "日目の夜";
}

function sourceLabel(c: Claim, book: Book) {
  const role = c.result_type === "seer" ? "占い" : "霊媒";
  const verdict = c.is_werewolf ? "黒" : "白";
  return c.day + "日目 " + book.name(c.claimant_id) + "の" + role + "報告、" +
    book.name(c.target_id) + "に" + verdict + "。発言へ";
}

function SplitReports({ book }: { book: Book }) {
  const byTarget = new Map<string, Claim[]>();
  for (const c of book.view.public_result_claims ?? []) {
    const group = byTarget.get(c.target_id) ?? [];
    group.push(c);
    byTarget.set(c.target_id, group);
  }
  return <>{[...byTarget].map(([target, claims]) => {
    if (!claims.some((c) => c.is_werewolf !== claims[0].is_werewolf)) return null;
    return <details className="nb-split" key={target} aria-label={book.name(target) + "の判定割れ"}>
      <summary>
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 3v17M8 21h8M3 7l18-2M5 7l-4 8a5 5 0 0 0 8 0ZM19 6l-4 8a5 5 0 0 0 8 0ZM1 15h8m6-1h8"/>
        </svg>
        判定割れ <strong>{book.name(target)}</strong><span>発言を比較</span>
      </summary>
      {claims.map((c, i) => {
        const source = book.source(c.source_message_id, c.claimant_id);
        const text = source && book.view.public_chat.find((m) => m.message_id === source)?.content;
        return <div className="nb-comparison" key={i}>
          <div className="nb-line">
            <Person id={c.claimant_id} book={book} />
            <small>{c.day}日目・{c.result_type === "seer" ? "占い" : "霊媒"}</small>
            <Verdict claim={c} />
          </div>
          {text && <blockquote>{text}</blockquote>}
          <div className="nb-line"><small>{subjectTime(c)}</small>
            {source && <button className="source-link" type="button" aria-label={sourceLabel(c, book)}
              onClick={() => book.onMessage(source)}>発言へ ↗</button>}
          </div>
        </div>;
      })}
    </details>;
  })}</>;
}

function reportData(view: GameView, kind: Claim["result_type"]) {
  const claims = (view.public_result_claims ?? []).filter((c) => c.result_type === kind);
  const authors = [...new Set([
    ...view.co_declarations.filter((c) => c.claimed_role === kind).map((c) => c.player_id),
    ...claims.map((c) => c.claimant_id),
  ])];
  return { claims, authors };
}

function Reports({ book, kind }: { book: Book; kind: Claim["result_type"] }) {
  const { view, name } = book;
  const { claims, authors } = reportData(view, kind);
  const title = kind === "seer" ? "占い報告" : "霊媒報告";
  return <section className="nb-records">
    <h3>{title}<small>{authors.length}人</small></h3>
    {!authors.length ? <p className="nb-muted">まだ{title}はありません</p> :
      <div className="nb-scroll">
        <table className="nb-grid nb-reports" aria-label={title}
          style={{ minWidth: 52 + authors.length * 98 }}>
          <thead><tr><th scope="col">報告日</th>
            {authors.map((id) => <th scope="col" key={id}><Person book={book} id={id} /></th>)}
          </tr></thead>
          <tbody>{book.days.map((day) => <tr data-today={day === book.days[0]} key={day}>
            <th scope="row">{day}日目</th>
            {authors.map((id) => {
              const reports = claims.filter((c) => c.day === day && c.claimant_id === id);
              return <td key={id}>{reports.length === 0 ? <span className="nb-missing">—</span> :
                reports.map((c, i) => {
                  const source = book.source(c.source_message_id, id);
                  const label = <><Portrait playerId={c.target_id} />
                    <span>{name(c.target_id)}</span><Verdict claim={c} /></>;
                  return <div key={i}>
                    {source ? <button type="button" className="nb-cell" aria-label={sourceLabel(c, book)}
                      title={sourceLabel(c, book)} onClick={() => book.onMessage(source)}>{label}</button>
                      : <span className="nb-cell">{label}</span>}
                    {c.referenced_day != null && c.referenced_day !== c.day - 1 &&
                      <small className="nb-offset">{subjectTime(c)}</small>}
                    {id === view.your_player_id && book.retract(
                      name(c.target_id) + "の判定を撤回します。", name(c.target_id) + "の判定を撤回",
                    )}
                  </div>;
                })}
              </td>;
            })}
          </tr>)}</tbody>
        </table>
      </div>}
  </section>;
}

function UnreadPlayers({ book }: { book: Book }) {
  const { view } = book;
  const [filter, setFilter] = useState("all");
  const [seer, setSeer] = useState("");
  const { claims, authors: seers } = reportData(view, "seer");
  const selected = seers.includes(seer) ? seer : "";
  const reported = new Set(claims.filter((c) => !selected || selected === c.claimant_id).map((c) => c.target_id));
  const declared = new Set(view.co_declarations.map((c) => c.player_id));
  const players = view.players.filter((p) => p.alive && !reported.has(p.player_id) &&
    (filter === "all" || declared.has(p.player_id) === (filter === "claimed")));
  return <section aria-label="未占いの生存者">
    <h3>未占いの生存者<small>{players.length}人</small></h3>
    <div className="nb-line nb-controls">
      <select aria-label="占い報告の範囲" value={selected} onChange={(e) => setSeer(e.target.value)}>
        <option value="">全員の報告</option>
        {seers.map((id) => <option key={id} value={id}>{book.name(id)}の報告</option>)}
      </select>
      <select aria-label="COで絞り込む" value={filter} onChange={(e) => setFilter(e.target.value)}>
        <option value="all">CO不問</option>
        <option value="none">COなし</option>
        <option value="claimed">COあり</option>
      </select>
    </div>
    <div className="nb-roster">
      {players.map((p) => <Person book={book} id={p.player_id} key={p.player_id} />)}
    </div>
    {players.length === 0 && <p className="nb-muted">条件に合う人はいません</p>}
  </section>;
}

function Claims({ book }: { book: Book }) {
  const { view } = book;
  return <>
    {view.phase === "discussion" && view.mock_proposal && <div className="nb-line">自分の吊り提案 → {book.name(view.mock_proposal)}
      {book.retract("吊り先を撤回します。", "吊り提案を撤回")}
    </div>}
    <SplitReports book={book} />
    <Reports book={book} kind="seer" />
    <Reports book={book} kind="medium" />
    <p className="nb-muted">公開申告のみ表示。白は「人狼ではない」という申告です。判定を押すと元の発言に移動します。</p>
    <section aria-label="役職のCO">
      <h3>役職のCO<small>{view.co_declarations.length}人</small></h3>
      {!view.co_declarations.length && <p className="nb-muted">まだ誰もCOしていません</p>}
      {view.co_declarations.map((c) => {
        const source = book.source(c.source_message_id, c.player_id);
        return <div className="nb-line nb-claim" key={c.player_id}>
          <Person id={c.player_id} book={book} />
          <span>{ROLE_LABELS[c.claimed_role]}CO<small>{c.day}日目</small></span>
          {source && <button className="source-link" type="button" aria-label={book.name(c.player_id) + "のCO発言へ"}
            onClick={() => book.onMessage(source)}>発言へ ↗</button>}
          {c.player_id === view.your_player_id && book.retract("COを撤回します。", "自分のCOを撤回")}
        </div>;
      })}
    </section>
    <UnreadPlayers book={book} />
  </>;
}

function Deaths({ book }: { book: Book }) {
  const { view, days } = book;
  if (!days.length) return <p className="nb-muted">最初の朝を迎えると記録が始まります。</p>;
  return <>
    <table className="nb-grid nb-deaths" aria-label="死亡履歴">
      <thead><tr><th scope="col">日付</th><th scope="col">朝の犠牲者</th><th scope="col">投票で処刑</th></tr></thead>
      <tbody>{days.map((day) => {
        const gone = view.players.filter((p) => deathDay(p) === day);
        const morning = gone.filter((p) => p.death_cause !== "executed");
        const executed = gone.filter((p) => p.death_cause === "executed");
        const voting = view.phase === "voting" || view.phase === "runoff";
        const resolved = day < days[0] || ["vote_result", "night", "game_over"].includes(view.phase);
        return <tr key={day} data-today={day === days[0]}>
          <th scope="row">{day}日目</th>
          <td>{morning.length ? morning.map((p) => <div key={p.player_id}>
            <Person book={book} id={p.player_id} />
            {p.death_cause === "first_victim" && <small>初日犠牲者</small>}
          </div>) : <span className="nb-missing">犠牲者なし</span>}</td>
          <td>{executed.length ? executed.map((p) => <Person key={p.player_id} id={p.player_id} book={book} />)
            : <span className="nb-missing">{resolved ? "処刑なし" : voting ? "投票中" : "投票前"}</span>}</td>
        </tr>;
      })}</tbody>
    </table>
    <p className="nb-muted">夜の犠牲者は発見した朝に記録します。「3朝」は3日目の朝に発見、「2処」は2日目に処刑。対戦中は夜の死因を伏せています。</p>
    <Reports book={book} kind="medium" />
  </>;
}

function Ballots({ book }: { book: Book }) {
  const { view } = book;
  const [chosen, select] = useState<number>();
  const [all, showAll] = useState(false);
  const days = [...new Set(view.vote_history.map((v) => v.day))].sort((a, b) => b - a);
  if (days.length === 0) return <p className="nb-muted">投票が終わると、ここで得票と投票先を確認できます。</p>;
  const day = chosen ?? days[0];
  const ballots = view.vote_history.filter((v) => v.day === day);
  const rounds = [...new Set(ballots.map((v) => v.round))].sort((a, b) => a - b);
  const voters = [...new Set(ballots.map((v) => v.voter_id))].map((id) => {
    const targets = rounds.map((round) => ballots.find((v) => v.round === round && v.voter_id === id)?.target_id);
    const changed = new Set(targets.filter(Boolean)).size > 1;
    return { id, targets, changed };
  });
  const changes = voters.filter((v) => v.changed).length;
  const firstSpeech = view.public_chat.find((m) => m.channel === "public" && m.day === day);
  return <>
    <div className="nb-line">
      <select aria-label="投票日" value={day} onChange={(e) => { select(Number(e.target.value)); showAll(false); }}>
        {days.map((d) => <option key={d} value={d}>{d}日目</option>)}
      </select>
      <span className="nb-count">{voters.length}人が投票</span>
    </div>
    <section>
      <h3>得票数</h3>
      {rounds.map((round) => {
        const counts = new Map<string, number>();
        for (const v of ballots) if (v.round === round) counts.set(v.target_id, (counts.get(v.target_id) ?? 0) + 1);
        return <div className="nb-tally" key={round}>
          <small>{round === 1 ? "初回" : "決選 " + round + "回目"}</small>
          <div>{[...counts].sort((a, b) => b[1] - a[1]).map(([id, count]) =>
            <span key={id}><Person book={book} id={id} compact /><b>{count}票</b></span>)}</div>
        </div>;
      })}
    </section>
    <section>
      <div className="nb-line">
        <h3>{rounds.length > 1 ? "票を変えた人　" + changes + "人" : "全員の投票先"}</h3>
        {changes > 0 && <button type="button" className="source-link" onClick={() => showAll(!all)}>
          {all ? "変更のみ" : "全員を見る"}</button>}
      </div>
      <div className="nb-scroll">
        <table className="nb-grid nb-ballots" aria-label="投票先の推移" style={{ minWidth: 92 + rounds.length * 80 }}>
          <thead><tr><th scope="col">投票者</th>{rounds.map((r) =>
            <th key={r} scope="col">{r === 1 ? "初回" : "決選 " + r + "回目"}</th>)}</tr></thead>
          <tbody>{voters.filter((v) => all || !changes || v.changed).map(({ id, targets }) =>
            <tr key={id}>
              <th scope="row"><Person book={book} id={id} /></th>
              {targets.map((target, i) => {
                const changed = Boolean(i && target && targets[i - 1] && target !== targets[i - 1]);
                return <td key={rounds[i]} data-changed={changed}>
                  {changed && <span aria-label="変更">→</span>}
                  {target ? <Person id={target} book={book} compact /> : "—"}
                </td>;
              })}
            </tr>)}</tbody>
        </table>
      </div>
    </section>
    {firstSpeech && <button className="nb-action" type="button" onClick={() => book.onMessage(firstSpeech.message_id)}>
      {day}日目の発言を読む ↗
    </button>}
  </>;
}

export function COPanel({ onMessage, onInspect, relationships }: NotebookProps) {
  const view = useGameStore((s) => s.view);
  const playerNames = useGameStore((s) => s.playerNames);
  const refresh = useGameStore((s) => s.refreshView);
  const [pending, setPending] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const [tab, setTab] = useState("占い表");
  const confirm = useRef<HTMLDivElement>(null);
  if (!view) return null;

  const canRetract = view.mock_mode === "history" && view.phase === "discussion" &&
    view.players.some((p) => p.player_id === view.your_player_id && p.alive);
  const retract = (content: string, label: string) => canRetract &&
    <button type="button" className="source-link" disabled={busy} aria-label={label}
      onClick={() => {
        setPending(content); setError(false);
        requestAnimationFrame(() => confirm.current?.focus());
      }}>撤回</button>;
  const publish = async () => {
    setBusy(true);
    try {
      await sendChat(view.session_id, pending);
      setPending("");
      await refresh();
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  };
  const book: Book = {
    view, onMessage, onInspect, retract,
    days: Array.from({ length: displayDay(view) }, (_, i) => displayDay(view) - i),
    name: (id) => playerNames[id] ?? view.players.find((p) => p.player_id === id)?.name ?? id,
    source: (id, author) => id && view.public_chat.some((m) => m.channel === "public" &&
      m.message_id === id && m.author_id === author) ? id : undefined,
  };
  const tabs = ["占い表", "死亡履歴", "投票履歴"];
  if (relationships) tabs.push("相関図");
  return <div className="co-panel notebook">
    <nav className="nb-nav" aria-label="推理手帳">
      {tabs.map((label) => <button type="button" key={label} aria-pressed={tab === label}
        onClick={(e) => {
          setTab(label);
          setPending("");
          e.currentTarget.closest(".handbook-body")?.scrollTo?.(0, 0);
        }}>{label}</button>)}
    </nav>
    {canRetract && pending && (
      <div className="claim-confirm nb-confirm" tabIndex={-1} ref={confirm}>
        <p>「{pending}」と全体に発言します。</p>
        {pending === "COを撤回します。" && <p>自分が出した判定もすべて撤回します。</p>}
        <button type="button" className="btn" disabled={busy} onClick={() => setPending("")}>戻る</button>
        <button type="button" className="btn btn--primary" disabled={busy} onClick={() => void publish()}>撤回を発言</button>
        {error && <p role="alert">送信できませんでした。もう一度お試しください。</p>}
      </div>
    )}
    {tab === "占い表" && <Claims book={book} />}
    {tab === "死亡履歴" && <Deaths book={book} />}
    {tab === "投票履歴" && <Ballots book={book} />}
    {tab === "相関図" && relationships}
  </div>;
}
