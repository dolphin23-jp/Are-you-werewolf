import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { controlDiscussion, passDiscussionTurn, sendChat } from "../../api/client";
import type { ChatChannel, ChatMessage, GameView } from "../../api/types";
import { playCue } from "../../sound/audio";
import { useGameStore } from "../../state/gameStore";
import { TypingIndicator } from "../common/TypingIndicator";
import { ChatHistory, ChatComparison } from "./ChatHistory";
import { displayDay } from "../council/publicDay";
import { dayLabel, normalizeSearch, speechKind, useBookmarks } from "./chatLog";
import "./chatDock.css";

interface ChatPanelProps {
  expanded?: boolean;
  onExpand?: (open: boolean) => void;
  focusMessage?: { id: string };
  privateRequest?: { turn: string; target?: string };
  onInspect?: (id: string) => void;
}

const CHANNEL_NAMES = { public: "全体", wolf: "人狼", freemason: "共有者" };
const EMPTY_DRAFT = { text: "", replies: [] as ChatMessage[] };
const messageDay = (m: ChatMessage) => m.phase ? displayDay({ day: m.day, phase: m.phase }) : m.day;

// Watch the two unfiltered, append-only transcripts. A poll can repeat or
// briefly regress to an older snapshot. Switching channels, filtering, or
// opening the dock must never turn those lines into notification sounds.
function useLiveArrival(view: GameView, tab: ChatChannel, expanded: boolean, reviewing: boolean) {
  const prior = useRef({ public: view.public_chat, private: view.private_chat });
  const [arrival, setArrival] = useState<{ id: string; kind: ReturnType<typeof speechKind> }>();

  useLayoutEffect(() => setArrival(undefined), [tab, expanded, reviewing]);

  useLayoutEffect(() => {
    const active = tab === "public" ? "public" : "private";
    const raw = tab === "public" ? view.public_chat : view.private_chat;
    const previous = prior.current[active];
    if (view.public_chat.length > prior.current.public.length) prior.current.public = view.public_chat;
    if (view.private_chat.length > prior.current.private.length) prior.current.private = view.private_chat;
    if (reviewing || raw.length <= previous.length) return;
    if (previous.length && raw[previous.length - 1]?.message_id !== previous.at(-1)?.message_id) return;
    const latest = raw.at(-1);
    if (!latest || latest.channel !== tab || messageDay(latest) !== displayDay(view)) return;
    if (tab === "public" && view.phase !== "discussion") return;

    // One cue for the latest line in a batch. A successful submit already
    // acknowledges our own line, even before its echo arrives in a poll.
    const kind = speechKind(view, latest);
    setArrival({ id: latest.message_id, kind });
    if (latest.author_id !== view.your_player_id) playCue(kind === "reply" ? "speak" : kind);
  }, [view, tab, reviewing]);

  useEffect(() => {
    if (!arrival) return;
    const timer = window.setTimeout(() => setArrival(undefined), 950);
    return () => window.clearTimeout(timer);
  }, [arrival]);
  return arrival;
}

export function ChatPanel(props: ChatPanelProps) {
  const view = useGameStore((s) => s.view);
  const sessionId = useGameStore((s) => s.sessionId);
  if (!view || !sessionId || view.session_id !== sessionId) return null;
  return <SessionChat key={`${sessionId}:${view.your_player_id}:${view.your_role}`}
    {...props} view={view} sessionId={sessionId} />;
}

function SessionChat({ view, sessionId, expanded = true, onExpand, focusMessage, privateRequest, onInspect }:
  ChatPanelProps & { view: GameView; sessionId: string }) {
  const names = useGameStore((s) => s.playerNames);
  const playerNames: Record<string, string> = Object.fromEntries(
    view.players.map((p) => [p.player_id, names[p.player_id] ?? p.name]),
  );
  const refreshView = useGameStore((s) => s.refreshView);
  const setError = useGameStore((s) => s.setError);
  const selectedSpeakerId = useGameStore((s) => s.selectedSpeakerId);
  const setSelectedSpeakerId = useGameStore((s) => s.setSelectedSpeakerId);

  const [tab, setTab] = useState<ChatChannel>("public");
  // Do not leave the compact composer in private mode after a night conference.
  useLayoutEffect(() => {
    if (view.phase === "discussion") setTab("public");
  }, [view.phase]);
  const [selectedDay, setSelectedDay] = useState<number | "all">("all");
  const [keyword, setKeyword] = useState("");
  const [onlySaved, setOnlySaved] = useState(false);
  const [privateSpeaker, setPrivateSpeaker] = useState<string | null>(null);
  const [comparison, setComparison] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const bookmarks = useBookmarks(sessionId, view.your_player_id);
  const speaker = tab === "public" ? selectedSpeakerId : privateSpeaker;
  const localSelection = useRef<string | null>(null);
  const query = normalizeSearch(keyword);
  const today = displayDay(view);
  const pastDay = selectedDay !== "all" && selectedDay < today;
  const filtered = Boolean(query || speaker || onlySaved);
  const reviewing = expanded && (pastDay || filtered);
  const arrival = useLiveArrival(view, tab, expanded, reviewing);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [focusComposer, setFocusComposer] = useState(false);
  // A jump from a private conversation to a public speech bubble must never
  // carry either the text or a private quote into the public composer.
  const [keptDraft, setKeptDraft] = useState<string>();
  const [drafts, setDrafts] = useState<Partial<Record<ChatChannel, typeof EMPTY_DRAFT>>>({});
  // A proposal is scoped to its night. Preserve ordinary private conversation.
  const draftDay = useRef(today);
  useLayoutEffect(() => {
    if (draftDay.current === today) return;
    draftDay.current = today;
    setKeptDraft(undefined);
    setDrafts(prev => {
      if (!prev.wolf || !/襲撃先|襲おう|を襲う|噛み先|噛もう|噛む|噛まないで|かみ先|かもう|にしよう[。！]?$|でいこう[。！]?$|に賛成[。！]?$/.test(prev.wolf.text)) return prev;
      return { ...prev, wolf: EMPTY_DRAFT };
    });
  }, [today]);
  const { text: draft, replies: replyingTo } = drafts[tab] ?? EMPTY_DRAFT;
  const updateDraft = (changes: Partial<typeof EMPTY_DRAFT>) => {
    if (tab === "wolf") setKeptDraft(undefined);
    setDrafts((all) => ({ ...all, [tab]: { ...(all[tab] ?? EMPTY_DRAFT), ...changes } }));
  };
  const [sending, setSending] = useState(false);
  const [sent, setSent] = useState<{ channel: ChatChannel }>();
  useEffect(() => {
    if (!sent) return;
    const timer = window.setTimeout(() => setSent(undefined), 1200);
    return () => window.clearTimeout(timer);
  }, [sent]);
  const [passing, setPassing] = useState(false);
  const [controlling, setControlling] = useState(false);
  const [jump, setJump] = useState<{ id: string }>();
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [newMessageCount, setNewMessageCount] = useState(0);
  const awaiting = view.phase === "discussion" && view.awaiting_your_speech;
  const waitToken = view.speech_wait_token;
  const seconds = view.speech_wait_remaining_seconds;
  const [countdown, setCountdown] = useState({ token: waitToken, seconds });
  const waitRemaining = countdown.token === waitToken ? countdown.seconds : seconds;
  const chatLogRef = useRef<HTMLDivElement>(null);
  const previousMessageCount = useRef(0);
  const followLatest = useRef(true);
  const autoPassedToken = useRef<string | null>(null);

  const scrollTop = useRef(0);
  // Normalize the transcript at the boundary. Private chat also stays open
  // through dawn, when the engine still records the preceding night's number.
  const channelMessages = (tab === "public" ? view.public_chat : view.private_chat)
    .filter((m) => m.channel === tab)
    .map((m) => m.phase === "dawn" ? { ...m, day: messageDay(m) } : m);
  const messages = channelMessages.filter((m) =>
    (selectedDay === "all" || m.day === selectedDay) &&
    (!speaker || m.author_id === speaker) &&
    (!onlySaved || bookmarks.has(m)) &&
    (!query || normalizeSearch(m.content).includes(query)),
  );
  const comparisonMessages = comparison.flatMap((id) =>
    channelMessages.filter((m) => m.message_id === id),
  );

  useLayoutEffect(() => {
    if (!selectedSpeakerId || localSelection.current === selectedSpeakerId) return;
    // A filter requested from a seat opens that player's public history.
    setTab("public");
    setSelectedDay("all");
    setOnlySaved(false);
    setKeyword("");
  }, [selectedSpeakerId]);

  // Only a new jump request changes the filters. Polls replace the entire
  // view object frequently, even while someone is reading an older day.
  const source = focusMessage && view.public_chat.find((m) => m.message_id === focusMessage.id);
  const focusedDay = source && messageDay(source) < today ? messageDay(source) : "all";
  const lastFocus = useRef<typeof focusMessage>();
  useLayoutEffect(() => {
    if (!focusMessage || lastFocus.current === focusMessage) return;
    lastFocus.current = focusMessage;
    setTab("public");
    localSelection.current = null;
    setSelectedSpeakerId(null);
    setSelectedDay(focusedDay);
    setOnlySaved(false);
    setKeyword("");
    setJump(focusMessage);
  }, [focusMessage, focusedDay, setSelectedSpeakerId]);

  useLayoutEffect(() => {
    setComparison([]);
    setCompareOpen(false);
  }, [tab]);

  useLayoutEffect(() => {
    if (!focusComposer) return;
    composerRef.current?.focus({ preventScroll: true });
    setFocusComposer(false);
  }, [focusComposer]);

  useLayoutEffect(() => {
    previousMessageCount.current = 0;
    scrollTop.current = 0;
    followLatest.current = !pastDay && !filtered;
    setNewMessageCount(0);
    if (chatLogRef.current) chatLogRef.current.scrollTop = 0;
  }, [tab, selectedDay, speaker, query, onlySaved, filtered, pastDay]);

  useLayoutEffect(() => {
    const log = chatLogRef.current;
    if (!log) return;
    log.scrollTop = followLatest.current ? log.scrollHeight : scrollTop.current;
  }, [expanded]);

  useLayoutEffect(() => {
    const log = chatLogRef.current;
    if (!log) return;
    const added = Math.max(0, messages.length - previousMessageCount.current);
    previousMessageCount.current = messages.length;
    if (jump) {
      const element = document.getElementById(`chat-${jump.id}`);
      if (element && log.contains(element)) {
        element.scrollIntoView?.({ block: "center" });
        followLatest.current = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
        scrollTop.current = log.scrollTop;
        setHighlightedId(jump.id);
      }
      setJump(undefined);
      return;
    }
    if (added === 0 || reviewing) return;
    if (followLatest.current) {
      log.scrollTo?.({ top: log.scrollHeight });
      setNewMessageCount(0);
    } else {
      setNewMessageCount((current) => current + added);
    }
  }, [expanded, tab, selectedDay, speaker, query, onlySaved, jump, messages.length, reviewing]);

  useEffect(() => {
    if (!highlightedId) return;
    const timer = window.setTimeout(() => setHighlightedId(null), 1800);
    return () => window.clearTimeout(timer);
  }, [highlightedId, jump]);

  useEffect(() => {
    setCountdown({ token: waitToken, seconds });
    if (!awaiting || view.discussion_paused) return;
    const timer = window.setInterval(
      () => setCountdown((current) => ({ ...current, seconds: Math.max(0, current.seconds - 1) })),
      1000,
    );
    return () => window.clearInterval(timer);
  }, [awaiting, waitToken, seconds, view.discussion_paused]);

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
  }, [refreshView, sessionId, setError, awaiting, view.discussion_paused, waitRemaining, waitToken]);

  // Explicit requests from the night panel and the target's seat go only
  // to the viewer's private channel. Keep each draft with its own audience.
  const lastPrivate = useRef<typeof privateRequest>();
  useLayoutEffect(() => {
    if (!privateRequest || lastPrivate.current === privateRequest) return;
    lastPrivate.current = privateRequest;
    const pack = view.your_role === "werewolf";
    if (!pack && view.your_role !== "freemason") return;
    setTab(pack ? "wolf" : "freemason");
    setSelectedSpeakerId(null);
    setPrivateSpeaker(null);
    setSelectedDay("all");
    setOnlySaved(false);
    setKeyword("");
    setCompareOpen(false);
    setJump(undefined);
    followLatest.current = true;
    setKeptDraft(undefined);
    const target = view.players.find(p => p.player_id === privateRequest.target);
    if (pack && target?.alive && today > 0 && target.player_id !== view.your_player_id &&
        !view.allies.includes(target.player_id)) {
      const proposal = "襲撃先：" + target.name;
      if (drafts.wolf?.text || drafts.wolf?.replies.length) {
        if (drafts.wolf.text !== proposal || drafts.wolf.replies.length) setKeptDraft(target.name);
      } else {
        setDrafts(previous => ({ ...previous, wolf: { text: proposal, replies: [] } }));
      }
    }
  }, [drafts.wolf, privateRequest, setSelectedSpeakerId, today, view]);

  const isAlive = view.players.find((p) => p.player_id === view.your_player_id)?.alive ?? false;
  const canUseWolfChat = view.your_role === "werewolf";
  const canUseFreemasonChat = view.your_role === "freemason";
  const multipleChannels = canUseWolfChat || canUseFreemasonChat;
  const canSendPublic = isAlive && view.phase === "discussion";
  const canSendPrivate =
    isAlive && !view.night_resolving && (tab === "wolf" ? canUseWolfChat : tab === "freemason" ? canUseFreemasonChat : false);
  const canWrite = tab === "public" ? canSendPublic : canSendPrivate;
  const canSend = canWrite && !reviewing;
  const availableDays = Array.from(new Set([
    ...Array.from({ length: today }, (_, i) => i + 1),
    ...channelMessages.map((m) => m.day),
  ])).sort((a, b) => a - b);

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
  const setSpeaker = (id: string | null) => {
    if (tab !== "public") setPrivateSpeaker(id);
    else {
      localSelection.current = id;
      setSelectedSpeakerId(id);
    }
  };
  const clearFilters = () => {
    setSpeaker(null);
    setKeyword("");
    setOnlySaved(false);
    setSelectedDay("all");
  };
  const goLive = () => {
    clearFilters();
    followLatest.current = true;
    if (chatLogRef.current) chatLogRef.current.scrollTop = chatLogRef.current.scrollHeight;
    setNewMessageCount(0);
  };
  const toggleCompare = (id: string) => {
    const next = comparison.includes(id) ? comparison.filter((item) => item !== id)
      : [...comparison.slice(-1), id];
    setComparison(next);
    setCompareOpen(next.length === 2);
  };

  const handleSend = async () => {
    const content = draft.trim();
    if (!content || !canSend || sending || replyingTo.some((m) => m.channel !== tab)) return;
    setSending(true);
    try {
      const result = await sendChat(
        sessionId,
        content,
        tab,
        replyingTo[0]?.message_id,
        replyingTo[0]?.content.slice(0, 160),
        replyingTo.slice(1).map((message) => message.message_id),
      );
      if (useGameStore.getState().sessionId !== sessionId) return;
      if (result?.ok === false) throw new Error("発言に失敗しました");
      updateDraft(EMPTY_DRAFT);
      setSent({ channel: tab });
      playCue("own");
      await refreshView();
    } catch (e) {
      setError(e instanceof Error ? e.message : "発言に失敗しました");
    } finally {
      setSending(false);
    }
  };

  const jumpToMessage = (messageId: string) => {
    const target = channelMessages.find((m) => m.message_id === messageId);
    if (!target) return;
    if (!messages.includes(target)) clearFilters();
    if (target.day < today) setSelectedDay(target.day);
    setJump({ id: messageId });
  };

  const selectReply = (message: ChatMessage) => {
    if (!canWrite || message.channel !== tab) return;
    updateDraft({ replies: [message] });
    if (reviewing || message.day < today) goLive();
    else jumpToMessage(message.message_id);
    setFocusComposer(true);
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
    if (channel === tab) return;
    setTab(channel);
    clearFilters();
    setPrivateSpeaker(null);
    setSelectedSpeakerId(null);
  };
  const latest = channelMessages.at(-1);
  const waiting = awaiting && !view.discussion_paused;
  const complete = import.meta.env.MODE === "pages" && view.phase === "discussion" &&
    view.discussion_progress.total > 0 &&
    view.discussion_progress.spoken >= view.discussion_progress.total;
  const notice = tab === "public" && view.mock_notice;
  const packChoices = today > 0 && tab === "wolf" && canSend
    ? view.players.filter((p) => p.alive && p.player_id !== view.your_player_id && !view.allies.includes(p.player_id))
    : [];
  const channel = CHANNEL_NAMES[tab];
  const privateChat = tab !== "public";
  // Typing IDs are scoped to the viewer, not the open conversation.
  const typing = !reviewing && !view.discussion_paused
    ? (view.typing_player_ids ?? []).filter((id) => id !== view.your_player_id &&
      (privateChat ? view.allies.includes(id) : view.phase === "discussion")) : [];
  const typingLabel = typing.map((id) => playerNames[id] ?? id).join("、") + "が書き込み中…";

  const expandedLog = expanded && (
    <>
      <div className="chat-log__navigation">
        <div className="chat-panel__tabs">
          <strong className="chat-log__title">発言ログ</strong>
          {(["public", "wolf", "freemason"] as const).map((id) => {
            if ((id === "wolf" && !canUseWolfChat) || (id === "freemason" && !canUseFreemasonChat)) return null;
            return (
              <button
                key={id}
                className={tab === id ? "tab tab--active" : "tab"}
                aria-pressed={tab === id}
                onClick={() => changeChannel(id)}
              >
                {id !== "public" && <svg className="chat-log__lock" aria-hidden="true" width="14" height="16"
                  viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round">
                  <path d="M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3" />
                </svg>}{CHANNEL_NAMES[id]}チャット
              </button>
            );
          })}
          {typing.length > 0 && <TypingIndicator label={typingLabel} />}
          {onExpand && (
            <button type="button" className="chat-dock__collapse" aria-label="チャットを閉じる" aria-expanded onClick={() => onExpand(false)}>
              <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
                <path d="m4 7 6 6 6-6" />
              </svg>
            </button>
          )}
        </div>

        <div className="chat-panel__days" aria-label="日付別ログ">
          <button className={selectedDay === "all" ? "tab tab--active" : "tab"} aria-pressed={selectedDay === "all"} onClick={() => setSelectedDay("all")}>全日程</button>
          {availableDays.map((day) => (
            <button key={day} className={selectedDay === day ? "tab tab--active" : "tab"} aria-pressed={selectedDay === day} aria-current={day === today ? "date" : undefined} onClick={() => setSelectedDay(day)}>
              {dayLabel(day)}
            </button>
          ))}
        </div>
      </div>
      <div className="chat-log__tools">
        {(tab === "public" || channelMessages.length > 0) && (
          <select aria-label="発言者で絞り込む" value={speaker ?? ""} onChange={(e) => setSpeaker(e.target.value || null)}>
            <option value="">発言者</option>
            {view.players.filter((p) => tab === "public" || channelMessages.some((m) => m.author_id === p.player_id))
              .map((p) => <option key={p.player_id} value={p.player_id}>{playerNames[p.player_id]}</option>)}
          </select>
        )}
        {speaker && (
          <button type="button" className="speaker-filter" onClick={() => setSpeaker(null)}
            aria-label={`${playerNames[speaker] ?? speaker}の発言のみ ×`}>×</button>
        )}
        <input type="search" value={keyword} aria-label="発言を検索" placeholder="発言を検索"
          onChange={(e) => setKeyword(e.target.value)} />
        <button type="button" aria-pressed={onlySaved} aria-label="お気に入りのみ"
          onClick={() => setOnlySaved(!onlySaved)} title="お気に入りのみ">
          ★ {channelMessages.filter(bookmarks.has).length}
        </button>
      </div>
      {comparison.length > 0 && (
        <div className="chat-log__compare-bar">
          {comparison.length === 1 ? <span>比較 1/2 · もう1件選択</span>
            : <button type="button" onClick={() => setCompareOpen(true)}>2件の発言を比較</button>}
          <button type="button" onClick={() => setComparison([])}>比較を解除</button>
        </div>
      )}

      <div
        className="chat-panel__log"
        ref={chatLogRef}
        onScroll={(event) => {
          const element = event.currentTarget;
          scrollTop.current = element.scrollTop;
          followLatest.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
          if (followLatest.current) {
            setNewMessageCount(0);
          }
        }}
      >
        <ChatHistory
          view={view} playerNames={playerNames} today={today} days={availableDays}
          selectedDay={selectedDay} filtered={filtered} tab={tab}
          messages={messages} channelMessages={channelMessages}
          canWrite={canWrite} highlightedId={highlightedId} bookmarks={bookmarks} arrival={arrival}
          comparison={comparison} onCompare={toggleCompare} onReply={selectReply}
          onReference={jumpToMessage}
          onAuthor={(id) => {
            if (!onInspect) return setSpeaker(id);
            followLatest.current = false;
            if (chatLogRef.current) scrollTop.current = chatLogRef.current.scrollTop;
            onInspect(id);
          }}
        />
        {tab === "public" && !filtered && visibleVotes.length > 0 && (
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

      {compareOpen && comparisonMessages.length === 2 &&
        <ChatComparison messages={comparisonMessages} names={playerNames}
          onDismiss={() => setCompareOpen(false)} onRemove={toggleCompare} />}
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
        {keptDraft && tab === "wolf" && privateRequest?.target && canSend &&
          <small className="kept-draft" role="status">
            入力中の下書きを残しました。{keptDraft}を提案するには下書きを空にして「襲撃の相談」から選んでください。
          </small>}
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
                <strong>一時停止中</strong>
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
        {!reviewing && !privateChat && view.phase === "discussion" && view.pending_questions.length > 0 && (
          <div className="pending-questions">
            <strong>あなたへの未回答質問</strong>
            {view.pending_questions.map((question) => {
              const source = channelMessages.find(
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
      </div>
    </>
  );

  return (
    <div className={`panel chat-panel chat-dock ${expanded ? "chat-dock--open" : "chat-dock--compact"}`} data-channel={tab}
      data-typing={typing.length > 0}>
      {!expanded && (
        <button
          className="chat-dock__bar"
          type="button"
          aria-label={`${channel}チャットを広げる`}
          aria-expanded={false}
          aria-describedby="chat-preview"
          onClick={() => {
            onExpand?.(true);
          }}
        >
          <span className="chat-dock__channel" title={typing.length ? typingLabel : undefined}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true">
              {privateChat ? <path d="M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3" />
                : <path d="M3 4h18v13H9l-5 4v-4H3z M7 9h10 M7 13h6" />}
            </svg>
            {privateChat ? `${channel}ログ` : "発言ログ"}
          </span>
          <span key={latest?.message_id} id="chat-preview" className="chat-dock__preview" data-arrival={arrival?.kind}>
            {notice && latest?.message_id === notice.message_id
              ? <b role="status">手帳に反映&#x3000;{notice.text}</b>
              : latest ? <>{latest.day < today && `${dayLabel(latest.day)} `}<b>{playerNames[latest.author_id] ?? latest.author_id}</b> {latest.content}</> : "まだ発言はありません"}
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
      {reviewing ? (
        <div className="chat-log__review">
          <span>{pastDay ? `${dayLabel(selectedDay)}の過去ログ` : "絞り込み中"} · 閲覧のみ</span>
          <button type="button" className="btn" onClick={goLive}>最新に戻る</button>
        </div>
      ) : (canSend || expanded) && (
        <div className="chat-composer" key={tab}>
          {replyingTo.length > 0 && (
            <div className="reply-preview">
              <span>返信先 {replyingTo.map((message) => `[${message.message_id}] ${playerNames[message.author_id] ?? message.author_id}${message.day < today ? "（" + dayLabel(message.day) + "）" : ""}`).join("、")}</span>
              <button type="button" onClick={() => updateDraft({ replies: [] })} aria-label="返信をキャンセル">×</button>
            </div>
          )}
          <div className="chat-composer__row">
            <textarea
              ref={composerRef}
              value={draft}
              rows={expanded ? 2 : 1}
              aria-label={`${channel}チャットへの発言`}
              onChange={(e) => {
                setSent(undefined);
                updateDraft({ text: e.target.value });
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              disabled={!canSend || sending}
              maxLength={1500}
              placeholder={!canSend ? "現在は発言できません" : privateChat ? `${channel}だけに発言…`
                : today > 1 ? `${dayLabel(today)}の全体に発言…` : "発言を入力..."}
            />
            <button className="btn" disabled={!canSend || sending || !draft.trim()} onClick={() => void handleSend()}
              data-sent={sent?.channel === tab && !draft}>
              <span>{multipleChannels ? `${channel}に送信` : "送信"}</span>
              {sent?.channel === tab && !draft &&
                <span className="chat-composer__sent" role="status">✓ 送信済</span>}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
