import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { sendChat } from "../api/client";
import { Strategy } from "../components/council/Strategy";
import { ChatPanel } from "../components/panels/ChatPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({ sendChat: vi.fn() }));

const wolf = makeView({
  phase: "night", your_role: "werewolf", allies: ["p1"], alpha_wolf_id: "p1",
  your_pack_candidates: [{ day: 1, wolf_id: "p1", target_id: "p2" }],
  counsel: { day: 2, reveal: "", vote: null, question: null, avoid: [], bluff: null, notes: {} },
});

afterEach(() => {
  cleanup();
  useGameStore.getState().reset();
  vi.clearAllMocks();
});

it("identifies the proposal and sends a private veto", async () => {
  render(<Strategy view={wolf} onChat={vi.fn()} />);
  expect(screen.getByText(/賛否の対象はHanakoの襲撃案 → Jiro/)).toBeVisible();
  fireEvent.click(screen.getByText("反対"));
  await waitFor(() => expect(sendChat).toHaveBeenCalledWith("s1", "反対", "wolf"));
  expect(await screen.findByText(/送信済み/)).toBeVisible();
});

it("keeps the board out of non-team views", () => {
  const {container} = render(<Strategy view={{...wolf, your_role:"villager"}} onChat={vi.fn()} />);
  expect(container).toBeEmptyDOMElement();
});

it.each([["襲撃先：Jiro",""],["昨日噛まれた人の発言を確認中","昨日噛まれた人の発言を確認中"]])(
  "handles wolf draft %s at dawn", (text, result) => {
    useGameStore.setState({ view: wolf, sessionId:"s1" });
    render(<ChatPanel />);
    fireEvent.click(screen.getByText("人狼チャット"));
    fireEvent.change(screen.getByRole("textbox"), { target:{value:text} });
    act(() => useGameStore.setState({ view: {...wolf, phase:"dawn"} }));
    expect(screen.getByRole("textbox")).toHaveValue(result);
  });
