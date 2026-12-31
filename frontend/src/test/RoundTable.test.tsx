import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { passDiscussionTurn } from "../api/client";
import { RoundTable } from "../components/council/RoundTable";
import { seating, speechLayout } from "../components/council/seating";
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
    expect(screen.getByText("初日犠牲者（Saburo）が死亡しました")).toBeInTheDocument();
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

  it("shows each manually stepped line immediately and resumes without replaying the backlog", () => {
    vi.useFakeTimers();
    const onMessage = vi.fn();
    const view = makeView();
    const first = view.public_chat[0];
    const second = { ...first, message_id: "m2", content: "次の発言" };
    const third = { ...second, author_id: "p2", message_id: "m3", content: "最新の発言" };
    const table = (public_chat: typeof view.public_chat, discussion_paused: boolean) =>
      <RoundTable view={{ ...view, public_chat, discussion_paused }} onMessage={onMessage} onInspect={vi.fn()}>
        待機中
      </RoundTable>;

    const { rerender } = render(table([first, second], false));
    expect(screen.getByText(first.content)).toBeVisible();
    rerender(table([first, second], true));
    expect(screen.getByText(second.content)).toBeVisible();
    rerender(table([first, second, third], true));
    fireEvent.click(screen.getByRole("button", { name: "Jiroの発言をチャットで開く" }));
    expect(onMessage).toHaveBeenCalledWith("m3");
    rerender(table([first, second, third], false));
    expect(screen.getByText(third.content)).toBeVisible();
  });

  it.each([[309, 267], [493, 337], [314, 381], [382, 625], [1059, 577]])(
    "keeps speech clear of all 17 seats and nameplates on a %d × %d stage",
    (width, height) => {
      const { rx, ry, size, seats } = seating(width, height, 17);
      for (const speaker of seats) {
        const bubble = speechLayout(rx, ry, size, speaker);
        const maxHeight = { short: 68, regular: 134, tall: 162 }[bubble.format];
        for (const seat of seats) {
          const diameter = size * (1 + .065 * seat.y / ry);
          const gapX = Math.abs(seat.x - bubble.x) - bubble.width / 2 - diameter * .55;
          const gapY = Math.abs(seat.y - bubble.y) - maxHeight / 2 - diameter / 2 - 8;
          expect(Math.max(gapX, gapY)).toBeGreaterThan(0);
        }
      }
    },
  );

  it("ignores a stale speech wait after entering a vote", () => {
    useGameStore.setState({ sessionId: "s1", view: makeView({
      phase: "voting", awaiting_your_speech: true, speech_wait_token: "old",
    }) });
    render(<MainGameScreen />);
    expect(screen.queryByText(/あなたの番/)).not.toBeInTheDocument();
    expect(passDiscussionTurn).not.toHaveBeenCalled();
  });
});
