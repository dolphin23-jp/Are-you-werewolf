import { Fragment, useEffect, useLayoutEffect, useRef, useState } from "react";
import { controlDiscussion, passDiscussionTurn, sendChat } from "../../api/client";
import type { ChatChannel, ChatMessage } from "../../api/types";
import { useGameStore } from "../../state/gameStore";
import { TypingIndicator } from "../common/TypingIndicator";
import { Portrait } from "../council/Portrait";
import "./chatDock.css";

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

interface ChatPanelProps {
  expanded?: boolean;
  onExpand?: (open: boolean) => void;
  focusMessage?: { id: string };
  onInspect?: (id: string) => void;
}

const CHANNEL_NAMES = { public: "全体", wolf: "人狼", freemason: "共有者" };
const EMPTY_DRAFT = { text: "", replies: [] as ChatMessage[] };

export function ChatPanel({ expanded = true, onExpand, focusMessage, onInspect }: ChatPanelProps) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  const playerNames = useGameStore((s) => s.playerNames);
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const selectedSpeakerId = useGameStore((s) => s.selectedSpeakerId);
  const setSelectedSpeakerId = useGameStore((s) => s.setSelectedSpeakerId);

  const [tab, setTab] = useState<ChatChannel>("public");
  const [selectedDay, setSelectedDay] = useState<number | "all">("all");
  // A jump from a private conversation to a public speech bubble must never
  // carry either the text or a private quote into the public composer.
  const [drafts, setDrafts] = useState<Partial<Record<ChatChannel, typeof EMPTY_DRAFT>>>({});
  const { text: draft, replies: replyingTo } = drafts[tab] ?? EMPTY_DRAFT;
  const updateDraft = (changes: Partial<typeof EMPTY_DRAFT>) => {
    setDrafts((all) => ({ ...all, [tab]: { ...(all[tab] ?? EMPTY_DRAFT), ...changes } }));
  };
  const [sending, setSending] = useState(false);
  const [passing, setPassing] = useState(false);
  const [controlling, setControlling] = useState(false);
  const [jump, setJump] = useState<{ id: string }>();
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [newMessageCount, setNewMessageCount] = useState(0);
  const awaiting = view?.phase === "discussion" && view.awaiting_your_speech;
  const waitToken = view?.speech_wait_token ?? null;
  const seconds = view?.speech_wait_remaining_seconds ?? 0;
  const [countdown, setCountdown] = useState({ token: waitToken, seconds });
  const waitRemaining = countdown.token === waitToken ? countdown.seconds : seconds;
  const chatLogRef = useRef<HTMLDivElement>(null);
  const previousMessageCount = useRef(0);
  const followLatest = useRef(true);
  const autoPassedToken = useRef<string | null>(null);

  useLayoutEffect(() => {
    if (!selectedSpeakerId) return;
    setTab("public");
    setSelectedDay("all");
  }, [selectedSpeakerId]);

  useLayoutEffect(() => {
    if (!focusMessage) return;
    setTab("public");
    setSelectedSpeakerId(null);
    setSelectedDay("all");
    setJump(focusMessage);
  }, [focusMessage, setSelectedSpeakerId]);

  useLayoutEffect(() => {
    previousMessageCount.current = 0;
    followLatest.current = true;
    setNewMessageCount(0);
  }, [tab, selectedDay, selectedSpeakerId, expanded]);

  useLayoutEffect(() => {
    const log = chatLogRef.current;
    if (!log || !view) return;
    const count = tab === "public" ? view.public_chat.length : view.private_chat.length;
    const added = Math.max(0, count - previousMessageCount.current);
    previousMessageCount.current = count;
    if (jump) {
      const element = document.getElementById(`chat-${jump.id}`);
      if (element && log.contains(element)) {
        element.scrollIntoView?.({ block: "center" });
        followLatest.current = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
        setHighlightedId(jump.id);
      }
      setJump(undefined);
      return;
    }
    if (added === 0) return;
    if (followLatest.current) {
      log.scrollTo?.({ top: log.scrollHeight });
      setNewMessageCount(0);
    } else if (selectedDay === "all" && !selectedSpeakerId) {
      setNewMessageCount((current) => current + added);
    }
  }, [expanded, tab, selectedDay, selectedSpeakerId, jump, view]);

  useEffect(() => {
    if (!highlightedId) return;
    const timer = window.setTimeout(() => setHighlightedId(null), 1800);
    return () => window.clearTimeout(timer);
  }, [highlightedId, jump]);

  useEffect(() => {
    setCountdown({ token: waitToken, seconds });
    if (!awaiting) return;
    const timer = window.setInterval(
      () => setCountdown((current) => ({ ...current, seconds: Math.max(0, current.seconds - 1) })),
      1000,
    );
    return () => window.clearInterval(timer);
  }, [awaiting, waitToken, seconds]);

  // Auto-pass at most once per wait. Keying off the server's token rather than a
  // boolean matters because the 2.5s poll re-runs this effect: a wait that stays at
  // zero would otherwise fire a pass request on every single poll.
  useEffect(() => {
    if (!awaiting || view.discussion_paused || waitRemaining > 0 || !sessionId) return;
    if (waitToken === null || autoPassedToken.current === waitToken) return;
    autoPassedToken.current = waitToken;
    void passDiscussionTurn(sessionId)
      .then(refreshView)
      .catch((error: unknown) => {
        setError(error instanceof Error ? error.message : "パスに失敗しました");
      });
  }, [refreshView, sessionId, setError, awaiting, view?.discussion_paused, waitRemaining, waitToken]);

  if (!view || !sessionId) return null;

  const isAlive = view.players.find((p) => p.player_id === view.your_player_id)?.alive ?? false;
  const canUseWolfChat = view.your_role === "werewolf";
  const canUseFreemasonChat = view.your_role === "freemason";
  const multipleChannels = canUseWolfChat || canUseFreemasonChat;
  const canSendPublic = isAlive && view.phase === "discussion";
  const canSendPrivate =
    isAlive && (tab === "wolf" ? canUseWolfChat : tab === "freemason" ? canUseFreemasonChat : false);
  const canSend = tab === "public" ? canSendPublic : canSendPrivate;

  const channelMessages =
    tab === "public" ? view.public_chat : view.private_chat.filter((m) => m.channel === tab);
  const availableDays = Array.from(
    new Set([
      ...channelMessages.map((message) => message.day),
      ...view.vote_history.map((vote) => vote.day),
      ...(tab === "public" && view.day > 0 ? [view.day] : []),
    ]),
  ).sort((a, b) => a - b);
  const messages = channelMessages.filter(
    (message) =>
      (selectedDay === "all" || message.day === selectedDay) &&
      (tab !== "public" || selectedSpeakerId === null || message.author_id === selectedSpeakerId),
  );
  const visibleVotes = view.vote_history.filter(
    (vote) => selectedDay === "all" || vote.day === selectedDay,
  );
  const voteGroups = Array.from(new Set(visibleVotes.map((vote) => `${vote.day}:${vote.round}`))).map(
    (key) => {
      const [day, round] = key.split(":").map(Number);
      const votes = visibleVotes.filter((vote) => vote.day === day && vote.round === round);
      const counts = new Map<string, string[]>();
      votes.forEach((vote) => counts.set(vote.target_id, [...(counts.get(vote.target_id) ?? []), vote.voter_id]));
      return { day, round, counts: [...counts.entries()].sort((a, b) => b[1].length - a[1].length) };
    },
  );
  const nameClass = (playerId: string) => {
    const role = view.co_declarations.find((claim) => claim.player_id === playerId)?.claimed_role;
    const confirmedWhite = (view.public_result_claims ?? []).some(
      (claim) => claim.target_id === playerId && !claim.is_werewolf,
    );
    return `chat-message__author player-name--${role ?? (confirmedWhite ? "white" : "gray")}`;
  };
  const publicDeathDay = (player: (typeof view.players)[number]) =>
    player.death_day === null
      ? null
      : player.death_cause === "night_death" || player.death_cause === "first_victim"
        ? player.death_day + 1
        : player.death_day;

  const handleSend = async () => {
    const content = draft.trim();
    if (!content || !canSend || sending) return;
    setSending(true);
    try {
      await sendChat(
        sessionId,
        content,
        tab,
        replyingTo[0]?.message_id,
        replyingTo[0]?.content.slice(0, 160),
        replyingTo.slice(1).map((message) => message.message_id),
      );
      updateDraft(EMPTY_DRAFT);
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "発言に失敗しました");
    } finally {
      setSending(false);
    }
  };

  const jumpToMessage = (messageId: string) => {
    if (!messages.some((m) => m.message_id === messageId)) {
      if (!channelMessages.some((m) => m.message_id === messageId)) return;
      setSelectedSpeakerId(null);
      setSelectedDay("all");
    }
    setJump({ id: messageId });
  };

  const selectReply = (message: ChatMessage) => {
    updateDraft({ replies: [message] });
    jumpToMessage(message.message_id);
  };

  const toggleQuestionReply = (message: ChatMessage) => {
    const selected = replyingTo.some((item) => item.message_id === message.message_id);
    updateDraft({
      replies: selected
        ? replyingTo.filter((item) => item.message_id !== message.message_id)
        : [...replyingTo, message],
    });
  };

  // Passing has its own in-flight flag: sharing `sending` made a pass disable the
  // send button and vice versa, even though they are independent actions.
  const handlePass = async () => {
    if (passing) return;
    setPassing(true);
    try {
      await passDiscussionTurn(sessionId);
      await refreshView();
    } catch (error) {
      setError(error instanceof Error ? error.message : "パスに失敗しました");
    } finally {
      setPassing(false);
    }
  };

  const handleDiscussionControl = async (action: "pause" | "resume" | "step") => {
    if (controlling) return;
    setControlling(true);
    try {
      await controlDiscussion(sessionId, action);
      await refreshView();
    } catch (error) {
      setError(error instanceof Error ? error.message : "AI議論の操作に失敗しました");
    } finally {
      setControlling(false);
    }
  };

  const changeChannel = (channel: ChatChannel) => {
    setTab(channel);
    setSelectedDay("all");
    setSelectedSpeakerId(null);
  };
  const latest = channelMessages.at(-1);
  const waiting = awaiting && !view.discussion_paused;
  const complete = import.meta.env.MODE === "pages" && view.phase === "discussion" &&
    view.discussion_progress.total > 0 &&
    view.discussion_progress.spoken >= view.discussion_progress.total;
  const notice = tab === "public" && view.mock_notice;
  const packChoices = view.mock_mode === "history" && tab === "wolf" && isAlive
    ? view.players.filter((p) => p.alive && p.player_id !== view.your_player_id && !view.allies.includes(p.player_id))
    : [];
  const channel = CHANNEL_NAMES[tab];
  const privateChat = tab !== "public";

  const expandedLog = expanded && (
    <>
      <div className="chat-panel__tabs">
        {(["public", "wolf", "freemason"] as const).map((id) => {
          if ((id === "wolf" && !canUseWolfChat) || (id === "freemason" && !canUseFreemasonChat)) return null;
          return (
            <button
              key={id}
              className={tab === id ? "tab tab--active" : "tab"}
              aria-pressed={tab === id}
              onClick={() => changeChannel(id)}
            >
              {CHANNEL_NAMES[id]}チャット
            </button>
          );
        })}
        {onExpand && (
          <button type="button" className="chat-dock__collapse" aria-label="チャットを閉じる" aria-expanded onClick={() => onExpand(false)}>
            <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
              <path d="m4 7 6 6 6-6" />
            </svg>
          </button>
        )}
      </div>

      <div className="chat-panel__days" aria-label="日付別ログ">
        <button className={selectedDay === "all" ? "tab tab--active" : "tab"} onClick={() => setSelectedDay("all")}>全日程</button>
        {availableDays.map((day) => (
          <button key={day} className={selectedDay === day ? "tab tab--active" : "tab"} onClick={() => setSelectedDay(day)}>
            {day}日目
          </button>
        ))}
      </div>

      {tab === "public" && selectedSpeakerId && (
        <button className="speaker-filter" onClick={() => setSelectedSpeakerId(null)}>
          {playerNames[selectedSpeakerId] ?? selectedSpeakerId}の発言のみ ×
        </button>
      )}

      <div
        className="chat-panel__log"
        ref={chatLogRef}
        onScroll={(event) => {
          const element = event.currentTarget;
          followLatest.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
          if (followLatest.current) {
            setNewMessageCount(0);
          }
        }}
      >
        {tab === "public" && selectedDay !== "all" && (
          <>
            {view.players.filter((player) => publicDeathDay(player) === selectedDay && player.death_cause === "first_victim").map((player) => (
              <p className="system-message" key={`first-${player.player_id}`}>初日犠牲者（{player.name}）が死亡しました</p>
            ))}
            {view.players.filter((player) => publicDeathDay(player) === selectedDay && player.death_cause === "night_death").length > 0 && (
              <p className="system-message">{view.players.filter((player) => publicDeathDay(player) === selectedDay && player.death_cause === "night_death").map((player) => player.name).join("、")}が死体となって発見されました</p>
            )}
            {selectedDay > 1 && selectedDay <= view.day && view.players.every(
              (player) => publicDeathDay(player) !== selectedDay || player.death_cause !== "night_death",
            ) && (
              <p className="system-message">昨夜は誰も死体となって発見されませんでした</p>
            )}
          </>
        )}
        {messages.length === 0 && <p className="chat-panel__empty">まだ発言はありません</p>}
        {messages.map((m, index) => {
          const source = m.reply_to
            ? channelMessages.find((candidate) => candidate.message_id === m.reply_to)
            : undefined;
          // A quote visually starts a new conversational unit. Keeping the author on
          // that line prevents a consecutive post from looking like somebody else's.
          const grouped = index > 0 && messages[index - 1].author_id === m.author_id && messages[index - 1].day === m.day && !m.reply_to;
          const showDay = selectedDay === "all" && (index === 0 || messages[index - 1].day !== m.day);
          return (
            <Fragment key={m.message_id}>
              {showDay && <div className="chat-day-separator">{m.day}日目</div>}
              <div
                id={`chat-${m.message_id}`}
                className={[
                  "chat-message",
                  m.author_id === view.your_player_id ? "chat-message--you" : "",
                  grouped ? "chat-message--grouped" : "",
                  highlightedId === m.message_id ? "chat-message--highlighted" : "",
                ].filter(Boolean).join(" ")}
              >
                <div className="chat-message__author-column">
                  {!grouped && (
                    <button
                      className={nameClass(m.author_id)}
                      onClick={() => onInspect ? onInspect(m.author_id) : setSelectedSpeakerId(m.author_id)}
                    >
                      <Portrait playerId={m.author_id} className="chat-dock__portrait" />
                      {playerNames[m.author_id] ?? m.author_id}
                    </button>
                  )}
                </div>
                <div className="chat-message__content">
                  {m.reply_to && (
                    <button
                      type="button"
                      className="chat-message__quote"
                      onClick={() => jumpToMessage(m.reply_to!)}
                    >
                      <strong>{source ? playerNames[source.author_id] ?? source.author_id : m.reply_to}</strong>
                      <span>{m.quote || source?.content.slice(0, 160) || "元発言を表示"}</span>
                    </button>
                  )}
                  {(m.references ?? []).length > 0 && (
                    <div className="chat-message__references">
                      同時返信:
                      {(m.references ?? []).map((messageId) => (
                        <button key={messageId} type="button" onClick={() => jumpToMessage(messageId)}>
                          [{messageId}]
                        </button>
                      ))}
                    </div>
                  )}
                  <span className="chat-message__body">
                    <MessageBody content={m.content} onReference={jumpToMessage} />
                  </span>
                  {notice && notice.message_id === m.message_id && (
                    <small className="claim-feedback" role="status">手帳に反映&#x3000;{notice.text}</small>
                  )}
                  <button
                    className="chat-message__reply-button"
                    type="button"
                    onClick={() => selectReply(m)}
                    aria-label={`${m.message_id}に返信`}
                  >
                    返信
                  </button>
                </div>
              </div>
            </Fragment>
          );
        })}
        {tab === "public" && selectedDay !== "all" && view.players
          .filter((player) => player.death_day === selectedDay && player.death_cause === "executed")
          .map((player) => (
            <p className="system-message" key={`executed-${player.player_id}`}>
              投票の結果、{player.name}が処刑されました
            </p>
          ))}
        {tab === "public" && visibleVotes.length > 0 && (
          <details className="vote-history">
            <summary>投票記録</summary>
            {voteGroups.map((group) => (
              <div key={`${group.day}-${group.round}`} className="vote-history__round">
                <strong>{group.day}日目 R{group.round}</strong>
                {group.counts.map(([targetId, voters], rank) => (
                  <p key={targetId}>{rank + 1}. {playerNames[targetId] ?? targetId} — {voters.length}票<br /><small>投票者: {voters.map((id) => playerNames[id] ?? id).join("、")}</small></p>
                ))}
              </div>
            ))}
          </details>
        )}
      </div>

      {newMessageCount > 0 && (
        <button
          className="new-message-badge"
          type="button"
          onClick={() => {
            const log = chatLogRef.current;
            log?.scrollTo?.({ top: log.scrollHeight });
            followLatest.current = true;
            setNewMessageCount(0);
          }}
        >
          新着 {newMessageCount} 件
        </button>
      )}

      <div className="chat-panel__input">
        {packChoices.length > 0 && (
          <label className="pack-choice">襲撃の相談
            <select value="" disabled={sending || Boolean(draft)} onChange={(e) => {
              if (e.target.value) updateDraft({ text: e.target.value, replies: [] });
            }}>
              <option value="">{draft ? "下書きあり" : "提案を下書き"}</option>
              {packChoices.map((p) => <option key={p.player_id} value={`襲撃先：${p.name}`}>{p.name}</option>)}
              <option value="襲撃先を撤回します。">提案を撤回</option>
            </select>
          </label>
        )}
        {view.phase === "discussion" && isAlive && (
          <div className="discussion-controls">
            {complete ? (
              <>
                <strong role="status">全員の発言が終了しました</strong>
                <button className="btn" type="button" disabled>次の1発言</button>
              </>
            ) : view.discussion_paused ? (
              <>
                <strong>AI議論は一時停止中です</strong>
                <button className="btn" type="button" disabled={controlling} onClick={() => void handleDiscussionControl("step")}>
                  次の1発言
                </button>
                <button className="btn" type="button" disabled={controlling} onClick={() => void handleDiscussionControl("resume")}>
                  自動進行を再開
                </button>
              </>
            ) : (
              <button className="btn" type="button" disabled={controlling} onClick={() => void handleDiscussionControl("pause")}>
                AI議論を一時停止
              </button>
            )}
          </div>
        )}
        {/* Shown to living players too: while a round is segmented and paced, the
            log can sit still for a while, and "how far along is this day" is the
            question that answers. It was previously visible only after you died. */}
        {view.phase === "discussion" && view.discussion_progress.total > 0 && (
          <small className="discussion-progress">
            AI議論進行: {view.discussion_progress.spoken}/{view.discussion_progress.total}
          </small>
        )}
        {waiting && (
          <div className="speech-waiting">
            <strong>あなたの発言を待っています（残り {waitRemaining} 秒）</strong>
            <button className="btn" type="button" disabled={passing} onClick={() => void handlePass()}>
              パス
            </button>
          </div>
        )}
        {!privateChat && view.phase === "discussion" && view.pending_questions.length > 0 && (
          <div className="pending-questions">
            <strong>あなたへの未回答質問</strong>
            {view.pending_questions.map((question) => {
              const source = view.public_chat.find(
                (message) => message.message_id === question.source_message_id,
              );
              return (
                <label
                  key={question.source_message_id}
                  className="pending-question"
                >
                  <input
                    type="checkbox"
                    checked={Boolean(source && replyingTo.some((item) => item.message_id === source.message_id))}
                    onChange={() => source && toggleQuestionReply(source)}
                    disabled={!source}
                  />
                  [{question.source_message_id}] {playerNames[question.asker] ?? question.asker}: 「{question.question}」
                </label>
              );
            })}
          </div>
        )}
        {(view.typing_player_ids ?? []).length > 0 && (
          <TypingIndicator label={`${(view.typing_player_ids ?? []).map((id) => playerNames[id] ?? id).join("、")}が書き込み中…`} />
        )}
      </div>
    </>
  );

  return (
    <div className={`panel chat-panel chat-dock ${expanded ? "chat-dock--open" : "chat-dock--compact"}`} data-channel={tab}>
      {!expanded && (
        <button
          className="chat-dock__bar"
          type="button"
          aria-label={`${channel}チャットを広げる`}
          aria-expanded={false}
          aria-describedby="chat-preview"
          onClick={() => {
            changeChannel(tab);
            onExpand?.(true);
          }}
        >
          <span className="chat-dock__channel">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true">
              {privateChat ? <path d="M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3" />
                : <path d="M3 4h18v13H9l-5 4v-4H3z M7 9h10 M7 13h6" />}
            </svg>
            {multipleChannels ? channel : "チャット"}
          </span>
          <span id="chat-preview" className="chat-dock__preview">
            {notice && latest?.message_id === notice.message_id
              ? <b role="status">手帳に反映&#x3000;{notice.text}</b>
              : latest ? <><b>{playerNames[latest.author_id] ?? latest.author_id}</b> {latest.content}</> : "まだ発言はありません"}
          </span>
          {complete ? <span className="chat-dock__alert">発言終了</span>
            : view.phase === "discussion" && view.discussion_paused && <span className="chat-dock__alert">一時停止中</span>}
          {waiting && <span className="chat-dock__alert" role="status">あなたの番 {waitRemaining}秒</span>}
          {view.phase === "discussion" && view.pending_questions.length > 0 && <span className="chat-dock__alert">質問 {view.pending_questions.length}</span>}
          <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <path d="m4 13 6-6 6 6" />
          </svg>
        </button>
      )}
      {expandedLog}
      {(canSend || expanded) && (
        <div className="chat-composer">
          {replyingTo.length > 0 && (
            <div className="reply-preview">
              <span>返信先 {replyingTo.map((message) => `[${message.message_id}] ${playerNames[message.author_id] ?? message.author_id}`).join("、")}</span>
              <button type="button" onClick={() => updateDraft({ replies: [] })} aria-label="返信をキャンセル">×</button>
            </div>
          )}
          <div className="chat-composer__row">
            <textarea
              value={draft}
              rows={expanded ? 2 : 1}
              aria-label={`${channel}チャットへの発言`}
              onChange={(e) => updateDraft({ text: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              disabled={!canSend || sending}
              maxLength={1500}
              placeholder={!canSend ? "現在は発言できません" : privateChat ? `${channel}だけに発言…` : "発言を入力..."}
            />
            <button className="btn" disabled={!canSend || sending || !draft.trim()} onClick={() => void handleSend()}>
              {multipleChannels ? `${channel}に送信` : "送信"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
