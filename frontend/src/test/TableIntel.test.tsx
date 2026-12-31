import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sendChat } from "../api/client";
import type { PublicResultClaimRecord } from "../api/types";
import { crew, privateRecords, publicReport, recordTime, tableIntel } from "../components/council/intelRecords";
import { SeatIntel, TableRecords } from "../components/council/TableIntel";
import { MainGameScreen } from "../components/screens/MainGameScreen";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client");
afterEach(() => {
  cleanup();
  useGameStore.setState({ sessionId: null, view: null, selectedSpeakerId: null });
  vi.clearAllMocks();
});

const reported: PublicResultClaimRecord = {
  day: 1, referenced_day: 0, result_type: "seer", target_id: "p2",
  claimant_id: "p1", is_werewolf: false, source_message_id: "m1",
};

describe("円卓の記録", () => {
  it("keeps the report date distinct and jumps only to an authenticated public source", () => {
    const other = { ...reported, claimant_id: "p3", is_werewolf: true, referenced_day: null };
    const view = makeView({ public_result_claims: [reported, other] });
    expect(recordTime(publicReport(view, reported))).toBe("初夜");
    expect(recordTime(publicReport(view, other))).toContain("対象日不明");
    const onMessage = vi.fn();
    const { container, rerender } = render(<TableRecords view={view} intel={tableIntel(view)}
      onMessage={onMessage} onInspect={vi.fn()} />);
    fireEvent.click(screen.getByText("発言へ ↗"));
    expect(onMessage).toHaveBeenCalledWith("m1");
    fireEvent.click(screen.getByRole("button", { name: /S Saburo/ }));
    expect(container.querySelectorAll("li")).toHaveLength(1);
    expect(container.querySelector(".intel-source")).toBeNull();
    const revised = makeView({ public_result_claims: [reported] });
    rerender(<TableRecords view={revised} intel={tableIntel(revised)} onMessage={onMessage} onInspect={vi.fn()} />);
    expect(container.querySelector("li")).toHaveTextContent("Hanako");
  });

  it("retains the seer's own verdict alongside split claims, then removes a withdrawn claim", () => {
    const other = { ...reported, claimant_id: "p3", is_werewolf: true };
    const view = makeView({ your_role: "seer", public_result_claims: [reported, other],
      your_divine_results: [{ day: 0, seer_id: "p0", target_id: "p2", is_werewolf: true }] });
    const { container, rerender } = render(<SeatIntel id="p2" intel={tableIntel(view)} />);
    expect(container.querySelector(".seat-report")).toHaveTextContent("割");
    expect(container.querySelector(".seat-private")).toHaveTextContent("占黒");
    rerender(<SeatIntel id="p2" intel={tableIntel({ ...view, public_result_claims: [reported] })} />);
    expect(container.querySelector(".seat-report")).toHaveTextContent("H初白");
    expect(container.querySelector(".seat-private")).toHaveTextContent("占黒");
  });

  it("filters other players' records and unresolved nights, even with unrelated fields present", () => {
    const view = makeView({ your_role: "medium", day: 2, last_resolved_night: 1, allies: ["p1"],
      your_pack_attacks: [{ wolf_id: "p1", target_id: "p2", day: 1 }],
      your_medium_results: [
        { medium_id: "p0", day: 1, target_id: "p3", is_werewolf: true },
        { medium_id: "p1", day: 1, target_id: "p3", is_werewolf: false },
        { medium_id: "p0", day: 2, target_id: "p2", is_werewolf: false },
      ] });
    expect(privateRecords(view)).toEqual([{ actor: "p0", kind: "medium", target: "p3", night: 1, black: true }]);
    expect(privateRecords({ ...view, your_role: "madman" })).toEqual([]);
    expect(crew(view, "p1")).toBeUndefined();
  });

  it("distinguishes a proposal from a previous attack after a new alpha takes over", () => {
    const view = makeView({ your_role: "werewolf", phase: "night", day: 2, last_resolved_night: 1,
      allies: ["p1", "p3"], alpha_wolf_id: "p1", is_alpha_wolf: false,
      your_pack_candidates: [{ wolf_id: "p1", target_id: "p2", day: 2 }, { wolf_id: "p3", target_id: "p2", day: 1 }],
      your_pack_attacks: [{ wolf_id: "p3", target_id: "p2", day: 1 }] });
    expect(crew(view, "p3")).toBe("人狼");
    expect(crew(view, "p1")).toBe("アルファ");
    expect(privateRecords(view).map(r => r.kind)).toEqual(["proposal", "attack"]);
  });

  it("shows the pack attack to a non-alpha at dawn, without revealing success", () => {
    const view = makeView({ your_role: "werewolf", phase: "dawn", allies: ["p1"],
      alpha_wolf_id: "p1", is_alpha_wolf: false, last_resolved_night: 1,
      your_pack_attacks: [{ wolf_id: "p1", target_id: "p2", day: 1 }] });
    useGameStore.setState({ sessionId: "s1", view });
    const { container } = render(<MainGameScreen />);
    const button = container.querySelector(".personal-result")!;
    expect(button).toHaveTextContent("Jiro襲撃");
    expect(button).not.toHaveTextContent(/成功|失敗/);
    expect(container.querySelector(".seat-private")).toHaveTextContent("襲1");
    fireEvent.click(button);
    expect(container.querySelector(".profile-intel")).toHaveTextContent("Hanako");
  });

  it("opens a private draft from a seat, never sending by itself or copying to public chat", () => {
    const view = makeView({ your_role: "werewolf", phase: "night", allies: ["p1"],
      alpha_wolf_id: "p1", is_alpha_wolf: false });
    useGameStore.setState({ sessionId: "s1", view });
    const { container } = render(<MainGameScreen />);
    fireEvent.click(container.querySelector('.seat[data-player-id="p2"]')!);
    fireEvent.click(screen.getByText("襲撃候補を相談"));
    expect(screen.getByLabelText("人狼チャットへの発言")).toHaveValue("襲撃先：Jiro");
    expect(sendChat).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("人狼チャットへの発言"), { target: { value: "まだ迷ってる" } });
    fireEvent.click(container.querySelector(".chat-dock__collapse")!);
    fireEvent.click(container.querySelector('.seat[data-player-id="p2"]')!);
    fireEvent.click(screen.getByText("襲撃候補を相談"));
    expect(screen.getByLabelText("人狼チャットへの発言")).toHaveValue("まだ迷ってる");
    expect(screen.getByText(/入力中の下書きを残しました/)).toBeVisible();
    act(() => useGameStore.setState({ view: { ...view, phase: "discussion", day: 2 } }));
    expect(screen.getByLabelText("全体チャットへの発言")).toHaveValue("");
  });
});
