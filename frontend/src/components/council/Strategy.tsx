import { useState } from "react";
import { sendChat } from "../../api/client";
import type { GameView } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { displayDay } from "./publicDay";
import { nightName } from "./intelRecords";
import "./strategy.css";

export function Strategy({ view, onChat }: { view: GameView; onChat: () => void }) {
  const [pick, setPick] = useState("");
  const [pending, setPending] = useState(false);
  const [status, setStatus] = useState("");
  const refresh = useGameStore(s => s.refreshView);
  const team = view.counsel;
  const wolf = view.your_role === "werewolf";
  if (!team || (!wolf && view.your_role !== "freemason")) return null;
  const me = view.your_player_id;
  const name = (id?: string | null) => view.players.find(p => p.player_id === id)?.name ?? "未定";
  const living = (id:string) => view.players.some(p => p.alive && p.player_id === id);
  const mates = view.allies.filter(living);
  const targets = view.players.filter(p => p.alive && p.player_id !== me && !view.allies.includes(p.player_id));
  const target = targets.find(p => p.player_id === pick);
  const today = displayDay(view);
  const last = view.last_resolved_night ?? -1;
  const candidates = (view.your_pack_candidates ?? []).filter(c => c.day === today && living(c.wolf_id) && living(c.target_id));
  const focus = candidates.find(c => c.wolf_id !== me && c.wolf_id === view.alpha_wolf_id)
    ?? candidates.find(c => c.wolf_id !== me);
  const attack = view.your_pack_attacks?.find(a => a.day === last);
  const active = !["runoff", "voting", "game_over"].includes(view.phase) && living(me) && !view.night_resolving && mates.length > 0;
  const messages = view.private_chat.filter(m => m.channel === (wolf ? "wolf" : "freemason"));
  const submit = async (text: string) => {
    if (pending || !active) return;
    setPending(true);
    try {
      await sendChat(view.session_id, text, wolf ? "wolf" : "freemason");
      await refresh();
      setStatus("送信済み　" + text);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "送信に失敗しました");
    } finally { setPending(false); }
  };
  const button = (label: string, text: string, disabled = false) =>
    <button type="button" key={label} disabled={disabled || pending} onClick={() => void submit(text)}>{label}</button>;
  const selected = target?.name ?? "";
  const ballot = (id: string, day: number) => view.vote_history.filter(v => v.voter_id === id && v.day === day)
    .map(v => name(v.target_id)).join(" → ");
  return <div className="strategy" data-pack={wolf}>
    <div className="strategy-head"><strong>{wolf ? "人狼限定" : "共有者限定"}</strong>
      <button type="button" onClick={onChat}>相談ログへ ›</button></div>
    <p>{view.allies.map(id => (id === view.alpha_wolf_id ? "α " : "") + name(id) + (living(id) ? "" : "（死亡）")).join("、")}
      {view.is_alpha_wolf && "　あなたがα"}</p>
    {last >= 0 && <section>
      <h3>{nightName(last)}の振り返り</h3>
      {team.notes[last]?.map((n,i) => <p key={i}>{n}</p>)}
      {wolf && <p>実際の襲撃先&#x3000;<strong>{attack ? name(attack.target_id) : "なし"}</strong></p>}
      {last > 0 && [me,...view.allies].map(id => ballot(id,last) &&
        <p key={id}>{name(id)}の投票&#x3000;{ballot(id,last)}</p>)}
      {!wolf && <p>相方の公開状況&#x3000;{view.freemason_partner_claims.some(c => view.allies.includes(c.claimant_id))
        ? "相方名まで公開済み" : view.co_declarations.some(c => view.allies.includes(c.player_id)) ? "CO済み" : "未公開"}</p>}
    </section>}
    <h3>{team.day}日目の方針</h3>
    <dl><dt>{wolf ? "占い騙り" : "CO方針"}</dt><dd>{wolf ? (team.bluff ? name(team.bluff) : "仲間は潜伏") : team.reveal}</dd>
      <dt>票合わせ</dt><dd>{name(team.vote)}</dd><dt>質問先</dt><dd>{name(team.question)}</dd></dl>
    {wolf && today > 0 && <>
      <h3>{nightName(today)}の襲撃相談</h3>
      {candidates.map(c => <p key={c.wolf_id}>{c.wolf_id === view.alpha_wolf_id && "α "}
        {c.wolf_id === me ? "自分" : name(c.wolf_id)}の案 → <strong>{name(c.target_id)}</strong>
        {team.avoid.includes(c.target_id) && "（反対あり）"}</p>)}
      {team.avoid.length > 0 && <p>回避希望&#x3000;{team.avoid.map(name).join("、")}</p>}
      <p>最終決定は{view.is_alpha_wolf ? "あなた（円卓で確定）" : name(view.alpha_wolf_id)}。現在は未確定です。</p>
    </>}
    {active ? <>
      <h3>仲間に送る · タップで即送信</h3>
      {!wolf && <div>{["両方CO","片方CO","潜伏"].map(t => button(t,t))}
        <p>片方COでは相方だけが名乗ります。自分のCOは全体チャットで行います。</p></div>}
      {wolf && !today && <div>{button("全員潜伏","全員潜伏")}{button("自分が騙る","私が占いを騙る")}
        {mates.map(id => button(name(id)+"が騙る",name(id)+"が占いを騙る"))}</div>}
      <select aria-label="作戦の対象" value={pick} onChange={e => setPick(e.target.value)}>
        <option value="">対象を選ぶ</option>
        {targets.map(p => <option key={p.player_id} value={p.player_id}>{p.name}</option>)}
      </select>
      <div>{button("票合わせ","指定："+selected,!target)}
        {view.phase !== "discussion" && button("質問を頼む","質問："+selected,!target)}
        {team.vote && button("票合わせ撤回","票合わせ撤回")}
        {team.question && button("質問撤回","質問撤回")}
      </div>
      {wolf && <div>{mates.map(id => button("身内切り・"+name(id),"身内切り："+name(id)))}</div>}
      {wolf && today > 0 && <div>{button("襲撃を提案","襲撃先："+selected,!target)}
        {button("回避希望",selected+"を噛まないで",!target)}
        {button("提案・回避を撤回","襲撃先を撤回します。")}</div>}
      <h3>クイック返信</h3>
      <p>{messages.at(-1)?.content}</p>
      <p>{wolf ? today > 0
        ? (focus ? "賛否の対象は" + name(focus.wolf_id) + "の襲撃案 → " + name(focus.target_id) : "仲間の襲撃案を待っています。") + " 保留で自分の提案と回避希望を撤回します。"
        : "反対で全員潜伏を提案します。別候補は投票先の提案です。"
        : "反対で潜伏を提案。別候補で投票先を変更。保留で票合わせと質問先を解除します。"}</p>
      <div>{button("賛成","賛成",wolf && today > 0 && !focus)}
        {button("反対","反対",wolf && today > 0 && !focus)}
        {button("別候補","別候補："+selected,!target)}
        {button("保留","保留")}</div>
      <p role="status">{status}</p>
    </> : <p>現在は記録の閲覧のみです。</p>}
  </div>;
}
