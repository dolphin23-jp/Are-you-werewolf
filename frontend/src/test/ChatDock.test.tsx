import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { passDiscussionTurn } from "../api/client";
import { ChatPanel } from "../components/panels/ChatPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({ passDiscussionTurn: vi.fn() }));

describe("Council chat", () => {
  afterEach(() => {
    act(() => useGameStore.getState().reset());
    vi.clearAllMocks();
  });

  it("previews the latest message, preserves a draft through expansion, and opens the speaker", () => {
    const onExpand = vi.fn();
    const onInspect = vi.fn();
    useGameStore.setState({ view: makeView(), sessionId: "s1", playerNames: { p1: "花子" } });
    const { rerender } = render(<ChatPanel expanded={false} onExpand={onExpand} />);

    const open = screen.getByRole("button", { name: "全体チャットを広げる" });
    expect(open).toHaveTextContent("花子 こんにちは");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "質問があります" } });
    fireEvent.click(open);
    expect(onExpand).toHaveBeenCalledWith(true);

    rerender(<ChatPanel expanded onExpand={onExpand} onInspect={onInspect} />);
    expect(screen.getByRole("textbox")).toHaveValue("質問があります");
    fireEvent.click(screen.getByRole("button", { name: "花子" }));
    expect(onInspect).toHaveBeenCalledWith("p1");
    fireEvent.click(screen.getByRole("button", { name: "チャットを閉じる" }));
    expect(onExpand).toHaveBeenLastCalledWith(false);
  });

  it("opens a public bubble without disclosing a private draft or reply", () => {
    const view = makeView({
      your_role: "werewolf",
      private_chat: [{ ...makeView().public_chat[0], message_id: "m2", content: "秘密の相談", channel: "wolf" }],
    });
    useGameStore.setState({ view, sessionId: "s1", playerNames: { p1: "花子" } });
    const { rerender, container } = render(<ChatPanel />);
    fireEvent.click(screen.getByRole("button", { name: "人狼チャット" }));
    fireEvent.click(screen.getByRole("button", { name: "m2に返信" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "秘密の返事" } });
    rerender(<ChatPanel expanded={false} />);
    expect(screen.getByRole("button", { name: "人狼チャットを広げる" })).toHaveTextContent("秘密の相談");

    rerender(<ChatPanel expanded focusMessage={{ id: "m1" }} />);
    expect(container.querySelector("#chat-m1")).toHaveClass("chat-message--highlighted");
    expect(screen.getByRole("textbox")).toHaveValue("");
    expect(screen.queryByText(/秘密の相談/)).not.toBeInTheDocument();
    expect(screen.queryByText(/返信先/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "人狼チャット" }));
    expect(screen.getByRole("textbox")).toHaveValue("秘密の返事");
    expect(screen.getByText(/返信先 \[m2\]/)).toBeInTheDocument();
  });

  it("clears both filters to reveal the selected bubble", () => {
    useGameStore.setState({ view: makeView({ day: 2 }), sessionId: "s1", selectedSpeakerId: "p0" });
    const { rerender, container } = render(<ChatPanel />);
    fireEvent.click(screen.getByRole("button", { name: "2日目" }));
    expect(container.querySelector("#chat-m1")).toBeNull();
    rerender(<ChatPanel focusMessage={{ id: "m1" }} />);
    expect(container.querySelector("#chat-m1")).toHaveClass("chat-message--highlighted");
    expect(useGameStore.getState().selectedSpeakerId).toBeNull();
  });

  it("keeps a turn available when the compact dock receives a fresh wait token", () => {
    useGameStore.setState({ view: makeView(), sessionId: "s1" });
    render(<ChatPanel expanded={false} />);
    act(() => useGameStore.setState({
      view: makeView({
        awaiting_your_speech: true,
        speech_wait_token: "new",
        speech_wait_remaining_seconds: 34,
      }),
    }));
    expect(screen.getByText("あなたの番 34秒")).toBeInTheDocument();
    expect(passDiscussionTurn).not.toHaveBeenCalled();
  });
});
