import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { castVote, resolveNight, submitNightAction } from "../api/client";
import { PhaseEffects } from "../components/council/PhaseEffects";
import { NightActionPanel } from "../components/panels/NightActionPanel";
import { VotePanel } from "../components/panels/VotePanel";
import { playCue } from "../sound/audio";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({ castVote: vi.fn(), resolveNight: vi.fn(), submitNightAction: vi.fn() }));
vi.mock("../sound/audio", () => ({ playCue: vi.fn() }));

describe("Council phase feedback", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    vi.clearAllMocks();
  });

  it("restarts the entrance only for a new phase or runoff, without decorative content in the reading order", () => {
    const view = makeView({ phase: "voting" });
    const { container, rerender } = render(<PhaseEffects view={view} />);
    const arrival = () => container.querySelector(".phase-fx__arrival");
    const first = arrival();
    expect(first).toBeInTheDocument();
    expect(container.firstChild).toHaveAttribute("aria-hidden", "true");
    rerender(<PhaseEffects view={{ ...view, public_chat: [] }} />);
    expect(arrival()).toBe(first);
    rerender(<PhaseEffects view={{ ...view, phase: "runoff", vote_round: 2 }} />);
    const second = arrival();
    expect(second).not.toBe(first);
    rerender(<PhaseEffects view={{ ...view, phase: "runoff", vote_round: 3 }} />);
    expect(arrival()).not.toBe(second);
    expect(playCue).not.toHaveBeenCalled();
  });

  it("previews the actual vote, keeps it editable after a rejection and plays a success cue only once", async () => {
    const view = makeView({ phase: "voting" });
    useGameStore.setState({ view, sessionId: "s1" });
    vi.mocked(castVote).mockRejectedValueOnce(new Error("投票失敗"));
    render(<main className="council">
      <button className="seat" data-player-id="p1">Hanako</button>
      <button className="seat" data-player-id="p2">Jiro</button>
      <VotePanel selection={{ id: "p1" }} />
    </main>);
    const vote = screen.getByRole("button", { name: "投票する" });
    expect(vote).toHaveTextContent("Hanakoに投票する");
    const first = screen.getByRole("button", { name: "Hanako" });
    const second = screen.getByRole("button", { name: "Jiro" });
    expect(first).toHaveAttribute("data-aim", "vote");
    expect(vi.mocked(playCue).mock.calls).toEqual([["target"]]);
    expect(castVote).not.toHaveBeenCalled();
    fireEvent.click(vote);
    await waitFor(() => expect(useGameStore.getState().error).toBe("投票失敗"));
    expect(vote).toBeEnabled();
    expect(playCue).not.toHaveBeenCalledWith("vote");
    fireEvent.change(screen.getByLabelText("投票先"), { target: { value: "p2" } });
    expect(vote).toHaveTextContent("Jiroに投票する");
    expect(first).not.toHaveAttribute("data-aim");
    expect(second).toHaveAttribute("data-aim", "vote");
    fireEvent.click(vote);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Jiroに投票しました"));
    expect(second).not.toHaveAttribute("data-aim");
    expect(vi.mocked(playCue).mock.calls).toEqual([["target"], ["target"], ["vote"]]);
    expect(castVote).toHaveBeenLastCalledWith("s1", "p2");
    act(() => useGameStore.setState({ view: { ...view, phase: "runoff", vote_round: 2, runoff_candidates: ["p2"] } }));
    expect(screen.getByLabelText("投票先")).toHaveValue("");
    expect(playCue).toHaveBeenCalledTimes(3);
  });

  it.each([
    ["seer", "divine", "占う"],
    ["hunter", "guard", "護衛する"],
    ["werewolf", "attack", "襲撃する"],
  ] as const)("keeps the %s target visible until confirmed", async (role, kind, label) => {
    const view = makeView({ phase: "night", your_role: role, is_alpha_wolf: true });
    useGameStore.setState({ view, sessionId: "s1" });
    render(<NightActionPanel />);
    const submit = screen.getByRole("button", { name: label });
    expect(submit).toBeDisabled();
    fireEvent.change(screen.getByLabelText("夜の行動の対象"), { target: { value: "p1" } });
    expect(submit).toHaveTextContent("Hanakoを" + label);
    expect(submitNightAction).not.toHaveBeenCalled();
    fireEvent.click(submit);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Hanakoに決めました"));
    expect(submitNightAction).toHaveBeenCalledWith("s1", kind, "p1");
    expect(vi.mocked(playCue).mock.calls).toEqual([["target"], [kind]]);
    expect(screen.queryByRole("combobox")).toBeNull();
  });

  it("does not signal an invalid choice or play the divine cue when skipping night zero", async () => {
    const view = makeView({ phase: "night", day: 0, your_role: "seer", first_victim_id: "p1" });
    useGameStore.setState({ view, sessionId: "s1" });
    render(<NightActionPanel selection={{ id: "p1" }} />);
    expect(screen.getByRole("button", { name: "占う" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "占わずに進める" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("初夜の占いを見送りました"));
    expect(resolveNight).toHaveBeenCalledWith("s1");
    expect(playCue).not.toHaveBeenCalled();
    expect(submitNightAction).not.toHaveBeenCalled();
  });
});
