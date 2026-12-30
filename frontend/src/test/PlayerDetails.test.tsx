import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PlayerDetails } from "../components/council/PlayerDetails";
import { targetAction } from "../components/council/targetAction";
import { VotePanel } from "../components/panels/VotePanel";
import { NightActionPanel } from "../components/panels/NightActionPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

describe("Council seat interactions", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    sessionStorage.clear();
  });

  it("shows public claims, speech and both sides of the vote, keeping secret chat private", () => {
    const onFilter = vi.fn();
    const view = makeView({
      co_declarations: [{ player_id: "p1", claimed_role: "seer", day: 1 }],
      public_result_claims: [
        { claimant_id: "p1", result_type: "seer", target_id: "p2", is_werewolf: true, day: 1 },
        { claimant_id: "p2", result_type: "seer", target_id: "p1", is_werewolf: false, day: 1 },
      ],
      vote_history: [
        { day: 1, round: 1, voter_id: "p1", target_id: "p2" },
        { day: 1, round: 1, voter_id: "p0", target_id: "p1" },
      ],
      private_chat: [{ ...makeView().public_chat[0], channel: "wolf", content: "非公開の会話" }],
    });
    useGameStore.setState({ view, sessionId: "s1" });
    render(<PlayerDetails playerId="p1" onFilter={onFilter} onTarget={vi.fn()} />);
    expect(screen.getByText(/占い師CO/)).toBeInTheDocument();
    expect(screen.getByText(/Hanako（占い）.*Jiro.*● 黒/)).toBeInTheDocument();
    expect(screen.getByText(/Jiro（占い）.*Hanako.*○ 白/)).toBeInTheDocument();
    expect(screen.getByText(/投票先.*Jiro/)).toBeInTheDocument();
    expect(screen.getByText(/得票.*1票.*Taro/)).toBeInTheDocument();
    expect(screen.getByText("こんにちは")).toBeInTheDocument();
    expect(screen.queryByText("非公開の会話")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /発言を見る/ }));
    expect(onFilter).toHaveBeenCalledWith("p1");
  });

  it("keeps personal notes and marks separate by player and session", () => {
    useGameStore.setState({ view: makeView(), sessionId: "s1" });
    const seat = (id: string) => <PlayerDetails playerId={id} onFilter={vi.fn()} onTarget={vi.fn()} />;
    const { rerender } = render(seat("p1"));
    fireEvent.change(screen.getByLabelText("自分用メモ"), { target: { value: "判定を再確認" } });
    fireEvent.click(screen.getByRole("button", { name: "要注意" }));
    rerender(seat("p2"));
    expect(screen.getByLabelText("自分用メモ")).toHaveValue("");
    rerender(seat("p1"));
    expect(screen.getByRole("button", { name: "要注意", pressed: true })).toBeInTheDocument();
    expect(screen.getByLabelText("自分用メモ")).toHaveValue("判定を再確認");
    act(() => useGameStore.setState({ view: makeView({ session_id: "s2" }), sessionId: "s2" }));
    expect(screen.getByLabelText("自分用メモ")).toHaveValue("");
  });

  it("prefills only eligible runoff candidates and leaves confirmation to the player", () => {
    const onTarget = vi.fn();
    const view = makeView({ phase: "runoff", vote_round: 2, runoff_candidates: ["p1"] });
    useGameStore.setState({ view, sessionId: "s1" });
    const seat = (id: string) => <PlayerDetails playerId={id} onFilter={vi.fn()} onTarget={onTarget} />;
    const { rerender } = render(seat("p2"));
    expect(screen.queryByText("投票先に選ぶ")).not.toBeInTheDocument();
    rerender(seat("p1"));
    fireEvent.click(screen.getByRole("button", { name: "投票先に選ぶ" }));
    expect(onTarget).toHaveBeenCalledWith("p1");
    rerender(<VotePanel selection={{ id: "p2" }} />);
    expect(screen.getByRole("button", { name: "投票する" })).toBeDisabled();
    const selection = { id: "p1" };
    rerender(<VotePanel selection={selection} />);
    expect(screen.getByRole("combobox")).toHaveValue("p1");
    expect(screen.getByRole("button", { name: "投票する" })).toBeEnabled();
    act(() => useGameStore.setState({ view: { ...view, vote_round: 3 } }));
    expect(screen.getByRole("combobox")).toHaveValue("");
  });

  it("respects the first-night rules and lets players revise the prefilled target", () => {
    const view = makeView({ day: 0, phase: "night", your_role: "seer", first_victim_id: "p1" });
    useGameStore.setState({ view, sessionId: "s1" });
    const { rerender } = render(<NightActionPanel selection={{ id: "p1" }} />);
    expect(screen.getByRole("button", { name: "占う" })).toBeDisabled();
    rerender(<NightActionPanel selection={{ id: "p2" }} />);
    expect(screen.getByRole("combobox")).toHaveValue("p2");
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "" } });
    expect(screen.getByRole("button", { name: "占う" })).toBeDisabled();
    rerender(<NightActionPanel selection={{ id: "p2" }} />);
    expect(screen.getByRole("combobox")).toHaveValue("p2");
    expect(targetAction({ ...view, your_role: "hunter" })).toBeNull();
  });

  it("only allows a living alpha to target a living non-wolf", () => {
    const view = makeView({ phase: "night", your_role: "werewolf", allies: ["p1"] });
    expect(targetAction(view)).toBeNull();
    const alpha = { ...view, is_alpha_wolf: true };
    expect(targetAction(alpha)?.candidates.map((p) => p.player_id)).toEqual(["p2"]);
    expect(targetAction({ ...alpha, your_player_id: "p3" })).toBeNull();
  });
});
