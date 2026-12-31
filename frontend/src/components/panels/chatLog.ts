import { useState } from "react";
import type { ChatMessage, GameView } from "../../api/types";

export const dayLabel = (day: number) => day === 0 ? "初夜" : `${day}日目`;
export const normalizeSearch = (text: string) => text.normalize("NFKC").toLowerCase().trim();

export function publicVerdict(view: GameView, id: string) {
  const results = view.public_result_claims?.filter((claim) => claim.target_id === id);
  if (!results?.length) return;
  if (results.every((claim) => claim.is_werewolf)) return "黒判定";
  if (results.every((claim) => !claim.is_werewolf)) return "白判定";
  return "白・黒両判定";
}

// Store IDs, never the contents of a private message. The parent remounts
// this hook for each game and viewer, just as it does for unsent drafts.
export function useBookmarks(sessionId: string, viewerId: string) {
  const key = `werewolf:bookmarks:${sessionId}:${viewerId}`;
  const [ids, setIds] = useState<Set<string>>(() => {
    try {
      const saved: unknown = JSON.parse(sessionStorage.getItem(key) ?? "[]");
      if (Array.isArray(saved)) return new Set(saved.filter((id) => typeof id === "string"));
    } catch {
      // A disabled or full session store still permits in-memory bookmarks.
    }
    return new Set();
  });
  const idFor = (m: ChatMessage) => `${m.channel}:${m.message_id}`;
  function toggle(m: ChatMessage) {
    const next = new Set(ids);
    const id = idFor(m);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setIds(next);
    try {
      sessionStorage.setItem(key, JSON.stringify([...next]));
    } catch {
      // The current game remains usable without storage.
    }
  }
  return { has: (m: ChatMessage) => ids.has(idFor(m)), toggle };
}
