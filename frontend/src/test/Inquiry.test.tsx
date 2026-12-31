import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { makeView } from "./fixtures/gameView";
import { ballot, readings, social } from "../components/council/mapData";
import { Board } from "../components/council/Map";
import { Reader } from "../components/screens/Reader";
import type { DebugView } from "../api/types";
afterEach(cleanup);

const view = makeView({
  vote_history: [
    { day: 1, round: 1, voter_id: "p0", target_id: "p1" },
    { day: 1, round: 2, voter_id: "p0", target_id: "p2" },
  ],
});
it("separates runoff changes from actual votes", () => {
  expect(ballot(view, 1, 2, true)).toMatchObject([
    { old: true, to: "p1" },
    { from: "p0", to: "p2", label: "票替え" },
  ]);
  expect(ballot(view, 1, 2)).toHaveLength(1);
});
it("excludes private chats and role records from public edges", () => {
  const game = makeView({
    your_role: "seer",
    day: 2,
    last_resolved_night: 1,
    your_divine_results: [{ day: 1, seer_id: "p0", target_id: "p2", is_werewolf: true }],
    private_chat: [{ ...view.public_chat[0], channel: "wolf", content: "Jiroを疑う" }],
  });
  expect(readings(game, false)).toEqual([]);
  expect(readings(game, true)[0].to).toBe("p2");
  expect(social(game)).toEqual([]);
});
it("does not show later votes or marks in the opening snapshot", () => {
  render(
    <Board
      initial="投票"
      entries={[
        { view: makeView({ vote_history: [] }), title: "初夜", marks: {} },
        { view, title: "1日目", marks: {} },
      ]}
      message={vi.fn()}
      mark={vi.fn()}
      inspect={vi.fn()}
    />,
  );
  expect(screen.getByText(/Taro → Jiro/)).toBeVisible();
  fireEvent.change(screen.getByLabelText("盤面の時点"), { target: { value: "0" } });
  expect(screen.queryByText(/Taro → Jiro/)).toBeNull();
  expect(screen.getByText(/該当する記録/)).toBeVisible();
});
it("reads private conversations only in a completed game and filters by chapter", () => {
  const game: DebugView = {
    ...view,
    phase: "game_over",
    players: [],
    victory_reason: "決着",
    winner: "village",
    is_draw: false,
    divine_records: [],
    medium_records: [],
    attack_records: [],
    guard_records: [],
    vote_records: [],
    death_records: [],
    chat_log: [
      ...view.public_chat,
      { ...view.public_chat[0], message_id: "w1", content: "秘密の話", day: 0, channel: "wolf", phase: "night" },
    ],
  };
  const { rerender } = render(<Reader game={game} />);
  fireEvent.change(screen.getByLabelText("読む日"), { target: { value: "初夜" } });
  expect(screen.getByText("秘密の話")).toBeVisible();
  expect(screen.queryByText("こんにちは")).toBeNull();
  rerender(<Reader game={{ ...game, phase: "discussion" }} />);
  expect(screen.queryByText("秘密の話")).toBeNull();
});

import { deathNotice } from "../components/council/deathNotice";
it("keeps the public verdict from the day of execution after a later correction", () => {
  const e = {
    actor_id: "p1",
    event_id: "e1",
    day: 1,
    source_message_id: "m1",
    target_id: "p3",
    role: "seer" as const,
    confidence: 1,
    referenced_day: 0,
    event_type: "ability_result" as const,
    result_is_werewolf: true,
  };
  const v = makeView({
    speech_events: [e, { ...e, day: 2, event_type: "result_correction", result_is_werewolf: false }],
  });
  expect(deathNotice(v, v.players[3])).toBe("Hanakoから黒判定を受けていたSaburoが投票で処刑されました");
  const after = makeView({ speech_events: [e, { ...e, event_type: "result_retraction" }] });
  expect(deathNotice(after, v.players[3])).not.toContain("黒");
});
it("reports the public CO and split without revealing a private cause or future verdict", () => {
  const v = makeView({
    co_declarations: [{ player_id: "p3", claimed_role: "seer", day: 1 }],
    public_result_claims: [{ day: 2, target_id: "p3", claimant_id: "p2", result_type: "seer", is_werewolf: true }],
  });
  const victim = { ...v.players[3], death_cause: "cursed" as const };
  expect(deathNotice(v, victim)).toBe("占い師COをしていたSaburoが死体となって発見されました");
  v.public_result_claims!.push({
    day: 2,
    target_id: "p3",
    claimant_id: "p1",
    result_type: "seer",
    is_werewolf: false,
  });
  expect(deathNotice(v, { ...victim, death_day: 2 })).toContain("Jiroから黒判定 / Hanakoから白判定");
});
