import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { passDiscussionTurn } from "../api/client";
import { MainGameScreen } from "../components/screens/MainGameScreen";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client");

describe("Round table", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.clearAllMocks();
    useGameStore.getState().reset();
  });

  it("shows the victim of night zero on the first morning before discussion increments the day", () => {
    const players = makeView().players;
    players[3] = { ...players[3], death_day: 0, death_cause: "first_victim" };
    useGameStore.setState({ sessionId: "s1", view: makeView({ day: 0, phase: "dawn", players }) });
    render(<MainGameScreen />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("1日目");
    expect(screen.getByText(/Saburo が犠牲/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Saburo・死亡の詳細" })).toBeEnabled();
  });

  it("paces batched public speech, skips earlier days and jumps to the tapped line", () => {
    vi.useFakeTimers();
    const line = makeView().public_chat[0];
    const view = makeView({
      day: 2,
      public_chat: [
        line, { ...line, day: 2, message_id: "m2", content: "質問があります" },
        { ...line, day: 2, message_id: "m3", author_id: "p2", content: "どうぞ" },
      ],
      private_chat: [{ ...line, day: 2, message_id: "m4", channel: "wolf", content: "秘密" }],
    });
    useGameStore.setState({ sessionId: "s1", view });
    const { container } = render(<MainGameScreen />);
    expect(screen.getByRole("button", { name: "Hanakoの発言をチャットで開く" })).toHaveTextContent("質問があります");
    act(() => vi.advanceTimersByTime(3000));
    fireEvent.click(screen.getByRole("button", { name: "Jiroの発言をチャットで開く" }));
    expect(container.querySelector("#chat-m3")).toHaveClass("chat-message--highlighted");
    expect(screen.queryByText("秘密")).not.toBeInTheDocument();
  });

  it("ignores a stale speech wait after entering a vote", () => {
    useGameStore.setState({ sessionId: "s1", view: makeView({
      phase: "voting", awaiting_your_speech: true, speech_wait_token: "old",
    }) });
    render(<MainGameScreen />);
    expect(screen.queryByText(/あなたの番/)).not.toBeInTheDocument();
    expect(passDiscussionTurn).not.toHaveBeenCalled();
  });
});
