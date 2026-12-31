import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { GameView } from "../api/types";
import { RolePanel } from "../components/panels/RolePanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

const players = makeView().players;
const firstVictim = { ...players[3], death_cause: "first_victim" as const, death_day: 0 };
const firstNight = () => screen.getByRole("region", { name: "初夜" });
const nightOne = () => screen.getByRole("region", { name: "1日目の夜" });
const show = (view: Partial<GameView>) => {
  act(() => useGameStore.setState({ view: makeView(view) }));
};

describe("personal night records", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    sessionStorage.clear();
  });

  it("keeps a real first-night reading separate from public claims and a skipped action", () => {
    const seer = { day: 0, your_role: "seer" } as const;
    show({ ...seer, phase: "night", last_resolved_night: null, first_victim_id: "p3" });
    render(<RolePanel />);
    expect(firstNight()).not.toHaveTextContent(/占いを見送り|犠牲者|Saburo/);

    show({ ...seer, phase: "dawn", last_resolved_night: 0 });
    expect(firstNight()).toHaveTextContent("占いを見送り");

    show({
      ...seer,
      phase: "dawn",
      last_resolved_night: 0,
      players: [...players.slice(0, 3), firstVictim],
      your_divine_results: [{ day: 0, seer_id: "p0", target_id: "p1", is_werewolf: false }],
      public_result_claims: [{ day: 1, claimant_id: "p2", result_type: "seer", target_id: "p1", is_werewolf: true }],
    });
    expect(firstNight()).toHaveTextContent("Hanako○ 白（人狼ではない）");
    expect(firstNight()).toHaveTextContent(/1日目の朝.*Saburo（初日犠牲者）/);
    expect(firstNight()).not.toHaveTextContent(/0日目|● 黒/);
  });

  it("shows the medium's executed target without counting them as a morning victim", () => {
    show({
      phase: "discussion", day: 2, your_role: "medium", last_resolved_night: 1,
      your_medium_results: [{ day: 1, medium_id: "p0", target_id: "p3", is_werewolf: true }],
    });
    render(<RolePanel />);
    expect(nightOne()).toHaveTextContent("霊媒結果処刑されたSaburo● 黒（人狼）");
    expect(nightOne()).toHaveTextContent("2日目の朝犠牲者なし");
    expect(firstNight()).toHaveTextContent("初夜はなし");
  });

  it("lists both morning deaths in seat order without diagnosing the guard or the causes", () => {
    show({
      phase: "dawn", day: 1, your_role: "hunter", last_resolved_night: 1,
      players: [
        players[0],
        { ...players[1], alive: false, death_cause: "night_death", death_day: 1 },
        { ...players[2], alive: false, death_cause: "night_death", death_day: 1 },
        firstVictim,
      ],
      your_guard_records: [{ day: 1, hunter_id: "p0", target_id: "p2" }],
      your_pack_attacks: [{ day: 1, wolf_id: "p1", target_id: "p2" }],
    });
    render(<RolePanel />);
    expect(nightOne()).toHaveTextContent("護衛先Jiro");
    expect(nightOne()).toHaveTextContent(/2日目の朝.*Hanako、Jiro/);
    expect(nightOne()).not.toHaveTextContent(/護衛成功|護衛失敗|襲撃|呪殺|Saburo/);
  });

  it("labels proposals, actual targets, and private conversations by phase and team", () => {
    const message = makeView().public_chat[0];
    const wolf: Partial<GameView> = {
      your_role: "werewolf", allies: ["p1"], day: 1,
      private_chat: [
        { ...message, channel: "wolf", day: 0, phase: "night", content: "潜伏しよう" },
        { ...message, channel: "wolf", day: 0, phase: "dawn", message_id: "m2", content: "今夜は誰にする？" },
        { ...message, channel: "freemason", message_id: "m3", content: "相方の相談" },
      ],
      your_pack_candidates: [{ day: 1, wolf_id: "p0", target_id: "p2" }],
    };
    show({ ...wolf, phase: "night", last_resolved_night: 0 });
    render(<RolePanel />);
    expect(firstNight()).toHaveTextContent("潜伏しよう");
    expect(firstNight()).not.toHaveTextContent(/今夜は誰|0日目/);
    expect(nightOne()).toHaveTextContent("今夜は誰にする？");
    expect(nightOne()).toHaveTextContent(/襲撃候補Jiro.*実際の襲撃先未確定/);
    expect(nightOne()).not.toHaveTextContent(/2日目の朝|相方の相談/);

    show({
      ...wolf, phase: "dawn", last_resolved_night: 1,
      your_pack_attacks: [{ day: 1, wolf_id: "p1", target_id: "p3" }],
    });
    expect(nightOne()).toHaveTextContent(/襲撃候補Jiro.*実際の襲撃先Saburo/);
    expect(nightOne()).toHaveTextContent(/2日目の朝犠牲者なし/);

    show({ ...wolf, your_role: "freemason", phase: "dawn", last_resolved_night: 1 });
    expect(nightOne()).toHaveTextContent("相方の相談");
    expect(nightOne()).not.toHaveTextContent(/襲撃|今夜は誰/);
  });

  it.each(["villager", "fox", "madman"] as const)("retains only %s's votes and local notes through dawn", (role) => {
    const view = {
      your_role: role,
      vote_history: [
        { day: 1, voter_id: "p0", target_id: "p1", round: 1 },
        { day: 1, voter_id: "p0", target_id: "p2", round: 2 },
        { day: 1, voter_id: "p2", target_id: "p0", round: 2 },
      ],
    };
    show({ ...view, phase: "vote_result", day: 1 });
    const { unmount } = render(<RolePanel />);
    fireEvent.change(screen.getByLabelText("1日目の推理メモ"), { target: { value: "票替えを確認" } });
    unmount();
    show({ ...view, phase: "dawn", day: 1, last_resolved_night: 1 });
    render(<RolePanel />);
    expect(nightOne()).toHaveTextContent("1回目 Hanako ／ 2回目 Jiro");
    expect(nightOne()).not.toHaveTextContent("Taro");
    expect(within(firstNight()).getByRole("textbox")).toHaveValue("");
    expect(within(nightOne()).getByRole("textbox")).toHaveValue("票替えを確認");
    show({ ...view, phase: "dawn", day: 1, session_id: "new" });
    expect(within(nightOne()).getByRole("textbox")).toHaveValue("");
  });
});
