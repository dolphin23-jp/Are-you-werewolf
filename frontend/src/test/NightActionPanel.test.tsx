import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveNight, submitNightAction } from "../api/client";
import type { GameView } from "../api/types";
import { NightActionPanel } from "../components/panels/NightActionPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({ resolveNight: vi.fn(), submitNightAction: vi.fn() }));
vi.mock("../sound/audio", () => ({ playCue: vi.fn() }));

function night(overrides: Partial<GameView> = {}) {
  const view = makeView({ phase: "night", ...overrides });
  useGameStore.setState({ view, sessionId: view.session_id });
  return view;
}

describe("Night turns", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    vi.clearAllMocks();
  });

  it.each([
    ["villager", 0, "朝から議論"],
    ["villager", 1, "発言や投票"],
    ["medium", 0, "自動で霊媒"],
    ["medium", 1, "Saburoの霊媒結果は朝"],
    ["medium", 2, "処刑者がいない"],
    ["hunter", 0, "護衛は1日目"],
    ["madman", 1, "作戦"],
    ["fox", 1, "占われると死亡"],
    ["freemason", 0, "相方と方針"],
    ["freemason", 1, "相方と方針"],
    ["werewolf", 0, "初夜は襲撃なし"],
    ["werewolf", 1, "Hanako（α）"],
  ] as const)("lets a %s consult privately or take notes before ending night %i", async (role, day, hint) => {
    night({ day, your_role: role, allies: ["p1"], alpha_wolf_id: day ? "p1" : "p0",
      is_alpha_wolf: role === "werewolf" && day === 0,
    });
    const onOpenPrivate = vi.fn(), onOpenRecords = vi.fn();
    render(<NightActionPanel onOpenPrivate={onOpenPrivate} onOpenRecords={onOpenRecords} />);
    expect(screen.queryByRole("combobox")).toBeNull();
    expect(screen.getByText(hint, { exact: false })).toBeVisible();
    const chat = role === "werewolf" || role === "freemason";
    fireEvent.click(screen.getByRole("button", { name: chat ? /チャット/ : "推理メモを開く" }));
    expect(onOpenPrivate).toHaveBeenCalledTimes(chat ? 1 : 0);
    expect(onOpenRecords).toHaveBeenCalledTimes(chat ? 0 : 1);
    expect(resolveNight).not.toHaveBeenCalled();

    const finish = screen.getByRole("button", { name: "夜を終える" });
    fireEvent.click(finish);
    expect(finish).toBeDisabled();
    fireEvent.click(finish);
    expect(await screen.findByRole("status")).toHaveTextContent("今夜の行動を終えました");
    expect(resolveNight).toHaveBeenCalledOnce();
    expect(resolveNight).toHaveBeenCalledWith("s1");
    expect(submitNightAction).not.toHaveBeenCalled();
  });

  it("shows only live non-pack suggestions and never commits an ally's proposal automatically", () => {
    const view = night({ day: 2, your_role: "werewolf", allies: ["p1"], alpha_wolf_id: "p1",
      your_pack_candidates: [
        { day: 2, wolf_id: "p1", target_id: "p2" },
        { day: 1, wolf_id: "p0", target_id: "p1" },
        { day: 2, wolf_id: "p0", target_id: "p3" },
      ],
    });
    const onOpenPrivate = vi.fn();
    render(<NightActionPanel onOpenPrivate={onOpenPrivate} />);
    expect(screen.getByText(/襲撃候補/)).toHaveTextContent("Jiro");
    expect(screen.queryByText("襲撃する")).toBeNull();

    act(() => useGameStore.setState({ view: { ...view, alpha_wolf_id: "p0", is_alpha_wolf: true } }));
    expect(screen.getByRole("option", { name: "Jiro 候補" })).toHaveValue("p2");
    expect(screen.getByRole("button", { name: "襲撃する" })).toBeDisabled();
    expect(screen.queryByRole("option", { name: /Hanako/ })).toBeNull();
    expect(screen.queryByText("夜を終える")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "人狼チャット" }));
    expect(onOpenPrivate).toHaveBeenCalledOnce();
    expect(submitNightAction).not.toHaveBeenCalled();
    expect(resolveNight).not.toHaveBeenCalled();
  });

  it("identifies previously checked or guarded targets without exposing other players' results", () => {
    const view = night({ day: 2, your_role: "seer", your_divine_results: [
      { day: 0, seer_id: "p0", target_id: "p1", is_werewolf: true },
      { day: 1, seer_id: "p0", target_id: "p1", is_werewolf: true },
      { day: 1, seer_id: "p1", target_id: "p2", is_werewolf: false },
    ] });
    render(<NightActionPanel />);
    expect(screen.getByRole("option", { name: "Hanako 1夜・黒" })).toHaveValue("p1");
    expect(screen.getByRole("option", { name: "Jiro" })).toHaveValue("p2");
    expect(screen.queryByText("占わずに進める")).toBeNull();

    act(() => useGameStore.setState({ view: { ...view, your_role: "hunter", your_guard_records: [
      { day: 1, hunter_id: "p0", target_id: "p2" },
    ] } }));
    expect(screen.getByRole("option", { name: "Hanako" })).toHaveValue("p1");
    expect(screen.getByRole("option", { name: "Jiro 前夜護衛" })).toBeEnabled();
    expect(screen.queryByText("夜を終える")).toBeNull();
  });

  it("allows retry on a failed request and locks further actions during AI processing or after death", async () => {
    const view = night();
    vi.mocked(resolveNight).mockRejectedValueOnce(new Error("送信失敗"));
    render(<NightActionPanel />);
    fireEvent.click(screen.getByRole("button", { name: "夜を終える" }));
    await waitFor(() => expect(useGameStore.getState().error).toBe("送信失敗"));
    expect(screen.getByRole("button", { name: "夜を終える" })).toBeEnabled();

    act(() => useGameStore.setState({ view: { ...view, your_role: "seer", night_resolving: true } }));
    expect(screen.getByRole("status")).toHaveTextContent("ほかの参加者の行動を待っています");
    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.queryByRole("combobox")).toBeNull();

    act(() => useGameStore.setState({ view: { ...view, your_player_id: "p3" } }));
    expect(screen.getByRole("status")).toHaveTextContent("脱落");
    expect(screen.queryByRole("button")).toBeNull();
    expect(resolveNight).toHaveBeenCalledOnce();
  });
});
