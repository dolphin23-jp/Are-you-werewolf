import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getDebugView } from "../api/client";
import type { DebugView } from "../api/types";
import { publicLinks } from "../components/council/relationships";
import { deathBadge, deathLabel } from "../components/council/records";
import { MainGameScreen } from "../components/screens/MainGameScreen";
import { Replay } from "../components/screens/Replay";
import { replayFrames } from "../components/screens/replayFrames";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client");

function finished(): DebugView {
  const view = makeView();
  return {
    session_id: "s1", phase: "game_over", day: 1, vote_round: 1, runoff_candidates: [],
    players: view.players.map(p => ({ ...p, is_human: p.player_id === "p0", role: "villager", team: "village" })),
    chat_log: [
      { ...view.public_chat[0], day: 0, phase: "night", channel: "wolf", content: "狼だけの相談" },
      { ...view.public_chat[0], day: 0, phase: "dawn", channel: "freemason", content: "朝に相談" },
      view.public_chat[0],
    ],
    last_resolved_night: 0,
    divine_records: [{ day: 0, seer_id: "p0", target_id: "p3", is_werewolf: true }],
    attack_records: [], guard_records: [], medium_records: [],
    vote_records: [
      { day: 1, round: 1, voter_id: "p0", target_id: "p1" },
      { day: 1, round: 2, voter_id: "p0", target_id: "p3" },
    ],
    death_records: [{ player_id: "p3", cause: "executed", day: 1 }],
    co_declarations: [], winner: "village", victory_reason: "村の勝利", is_draw: false,
  };
}

afterEach(() => {
  cleanup();
  useGameStore.getState().reset();
  sessionStorage.clear();
  vi.resetAllMocks();
});

describe("推理手帳と円卓", () => {
  it("uses the discovery date and masks overnight causes until the reveal", () => {
    const p = makeView().players[3];
    expect(deathBadge(p)).toBe("1処");
    for (const cause of ["attacked", "cursed", "night_death"] as const) {
      const victim = { ...p, death_cause: cause };
      expect(deathLabel(victim)).toBe("2日目朝・夜の犠牲者");
      expect(deathBadge(victim)).toBe("2朝");
    }
    expect(deathLabel({ ...p, death_cause: "cursed", death_day: 0 }, true)).toBe("1日目朝・呪殺");
  });

  it("shows a private mark immediately, then lets a reader follow a timeline entry to its source", () => {
    const view = makeView();
    useGameStore.setState({ view, sessionId: view.session_id });
    const { container } = render(<MainGameScreen />);
    const btn = (name: string) => screen.getByRole("button", { name, hidden: true });
    fireEvent.click(btn("Hanako・生存の詳細"));
    fireEvent.click(btn("要注意"));
    expect(btn("Hanako・生存の詳細").querySelector(".seat-mark")).toHaveTextContent("!");
    fireEvent.click(btn("人物別年表"));
    fireEvent.click(screen.getByRole("button", { name: /元の発言へ.*こんにちは/, hidden: true }));
    expect(container.querySelector("#chat-m1")).toHaveClass("chat-message--highlighted");
  });

  it("separates stated opinions from actual votes and ignores questions and private speech", () => {
    const base = makeView();
    const lines = ["Jiroを疑っています。", "Jiroは白寄りだ。", "Jiroに投票します。", "Jiroは怪しい？",
      "「Jiroは怪しい」と言った？", "Jiroを疑ってない。", "Jiroを信じていません。"];
    const view = makeView({
      public_chat: lines.map((content, i) => ({ ...base.public_chat[0], message_id: String(i), content })),
      private_chat: [{ ...base.public_chat[0], channel: "wolf", content: "Jiroは人狼だ。" }],
      vote_history: [{ day: 1, round: 1, voter_id: "p1", target_id: "p3" }],
    });
    const links = publicLinks(view);
    expect(links.map(r => r.kind)).toEqual(["疑い", "擁護", "投票宣言", "投票"]);
    expect(links[0]).toMatchObject({ inferred: true, source: "0", from: "p1", to: "p2" });
    expect(links[3]).toMatchObject({ round: 1, to: "p3" });
  });

  it("combines yesterday's execution and this morning's deaths without leaking roles", () => {
    const view = makeView({ phase: "dawn" });
    view.players[1] = { ...view.players[1], alive: false, death_day: 1, death_cause: "cursed" };
    useGameStore.setState({ view, sessionId: view.session_id });
    render(<MainGameScreen />);
    fireEvent.click(screen.getByRole("button", { name: "朝のまとめ・夜の記録" }));
    const panel = screen.getByLabelText("朝のまとめ");
    expect(panel).toHaveTextContent("2日目の朝");
    expect(panel).toHaveTextContent(/昨日の処刑.*Saburo.*朝の犠牲者.*Hanako/);
    expect(panel).not.toHaveTextContent("妖狐");
  });
});

describe("試合リプレイ", () => {
  it("keeps secret actions behind the final result, including a terminal night with no deaths", () => {
    const game = finished();
    expect(replayFrames({ ...game, phase: "discussion" })).toEqual([]);
    const frames = replayFrames(game);
    expect(frames[0].lines).toContain("狼だけの相談");
    expect(frames.find(f => f.lines.includes("朝に相談"))?.chapter).toBe("1日目の朝");
    expect(frames.find(f => f.title.startsWith("決選"))?.lines[0]).toContain("Taro※");
    expect(frames.some(f => f.chapter === "2日目の朝")).toBe(false);
    const quiet = replayFrames({ ...game, last_resolved_night: 1 });
    expect(quiet.at(-2)).toMatchObject({ chapter: "2日目の朝", lines: ["犠牲者なし"] });
  });

  it("loads only on request, reveals all seats and seeks to the end", async () => {
    const { rerender } = render(<Replay view={makeView()} />);
    expect(screen.queryByText(/試合をリプレイ/)).toBeNull();
    rerender(<Replay view={makeView({ phase: "game_over" })} />);
    expect(getDebugView).not.toHaveBeenCalled();
    vi.mocked(getDebugView).mockResolvedValue(finished());
    fireEvent.click(screen.getByText(/試合をリプレイ/));
    const sheet = within(await screen.findByLabelText("試合リプレイ"));
    expect(sheet.getByText("狼だけの相談")).toBeInTheDocument();
    fireEvent.change(sheet.getByLabelText("再生する場面"), { target: { value: "終局" } });
    expect(sheet.getByText("村の勝利")).toBeInTheDocument();
    expect(sheet.getByText("1日目・投票で処刑")).toBeInTheDocument();
  });
});
