import { StrictMode } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sendChat } from "../api/client";
import type { ChatMessage, GameView } from "../api/types";
import { RoundTable } from "../components/council/RoundTable";
import { ChatPanel } from "../components/panels/ChatPanel";
import { playCue } from "../sound/audio";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../sound/audio", () => ({ playCue: vi.fn() }));
vi.mock("../api/client", () => ({ sendChat: vi.fn() }));

function update(view: GameView) {
  act(() => useGameStore.setState({ sessionId: view.session_id, view }));
}

const line = makeView().public_chat[0];
const next = { ...line, author_id: "p2", message_id: "m2", content: "COはある？" };

describe("Live discussion effects", () => {
  afterEach(() => {
    cleanup();
    sessionStorage.clear();
    useGameStore.getState().reset();
    vi.resetAllMocks();
  });

  it("cues one live arrival, never history, duplicate polls, filters, or overlay changes", () => {
    update(makeView());
    const panel = (expanded: boolean) => <StrictMode><ChatPanel expanded={expanded} /></StrictMode>;
    const { container, rerender } = render(panel(false));
    expect(playCue).not.toHaveBeenCalled();
    const newer = makeView({ public_chat: [line, next] });
    update(newer);
    expect(playCue).toHaveBeenCalledWith("speak");
    expect(container.querySelector("#chat-preview")).toHaveAttribute("data-arrival", "speak");
    update({ ...newer, public_chat: [...newer.public_chat] });
    rerender(panel(true));
    expect(container.querySelector("#chat-m2")).not.toHaveAttribute("data-arrival");
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "CO" } });
    update(makeView({ public_chat: [line, next, { ...line, message_id: "m3" }] }));
    fireEvent.click(screen.getByRole("button", { name: "最新に戻る" }));
    update(makeView());
    update(newer);
    rerender(panel(false));
    expect(playCue).toHaveBeenCalledTimes(1);
  });

  it("marks the speaking seat, distinguishes a real CO and a direct reply, and stops typing when paused", () => {
    const mine = { ...line, author_id: "p0" };
    const initial = makeView({ public_chat: [mine], typing_player_ids: ["p2"] });
    const scene = (view: GameView) => <>
      <RoundTable view={view} onInspect={vi.fn()} onMessage={vi.fn()}>待機</RoundTable>
      <ChatPanel />
    </>;
    update(initial);
    const { container, rerender } = render(scene(initial));
    expect(container.querySelector(".seat-signal")).toBeNull();
    expect(container.querySelectorAll(".seat-status.typing i")).toHaveLength(3);
    expect(screen.getByText("Jiroが書き込み中…")).toBeInTheDocument();
    const claim = { ...next, content: "占い師です" };
    const claimed = makeView({
      discussion_paused: true, typing_player_ids: ["p2"], public_chat: [mine, claim],
      co_declarations: [{ player_id: "p2", day: 1, claimed_role: "seer", source_message_id: "m2" }],
    });
    update(claimed);
    rerender(scene(claimed));
    expect(container.querySelector(".seat-status.typing")).toBeNull();
    expect(container.querySelector(".seat[data-speech=claim] .seat-signal")).toBeInTheDocument();
    expect(container.querySelector(".table-speech small")).toHaveTextContent("CO");
    expect(container.querySelector("#chat-m2")).toHaveAttribute("data-arrival", "claim");
    const reply = { ...line, message_id: "m3", reply_to: mine.message_id };
    const answered = { ...claimed, public_chat: [mine, claim, reply] };
    update(answered);
    rerender(scene(answered));
    expect(container.querySelector(".table-speech")).toHaveAttribute("data-speech", "mention");
    expect(container.querySelector("#chat-m3")).toHaveAttribute("data-arrival", "mention");
    expect(vi.mocked(playCue).mock.calls).toEqual([["claim"], ["mention"]]);
  });

  it("only cues current private messages inside the authorized active channel", () => {
    const whisper: ChatMessage = { ...next, channel: "wolf", content: "内緒の相談" };
    const initial = makeView({ your_role: "werewolf", allies: ["p2"], typing_player_ids: ["p1"] });
    update(initial);
    const { container } = render(<ChatPanel />);
    update({ ...initial, private_chat: [whisper] });
    fireEvent.click(screen.getByRole("button", { name: "人狼チャット" }));
    expect(container.querySelector(".typing-indicator")).toBeNull();
    expect(playCue).not.toHaveBeenCalled();
    update({ ...initial, typing_player_ids: ["p2"], private_chat: [whisper, { ...whisper, message_id: "m3" }] });
    expect(screen.getByText("Jiroが書き込み中…")).toBeInTheDocument();
    expect(container.querySelector("#chat-m3")).toHaveAttribute("data-arrival", "whisper");
    fireEvent.click(screen.getByRole("button", { name: "全体チャット" }));
    expect(screen.queryByText("内緒の相談")).toBeNull();
    expect(vi.mocked(playCue).mock.calls).toEqual([["whisper"]]);
  });

  it("acknowledges successful sends once, never a failed attempt or the server echo", async () => {
    vi.mocked(sendChat).mockRejectedValueOnce(new Error("再送してください"))
      .mockResolvedValueOnce({ ok: false, message_id: "" })
      .mockResolvedValueOnce({ ok: true, message_id: "m2" });
    update(makeView());
    render(<ChatPanel />);
    const text = screen.getByRole("textbox");
    fireEvent.change(text, { target: { value: "発言します" } });
    for (let attempt = 0; attempt < 2; attempt++) {
      fireEvent.click(screen.getByRole("button", { name: "送信" }));
      await waitFor(() => expect(text).toBeEnabled());
      expect(text).toHaveValue("発言します");
      expect(playCue).not.toHaveBeenCalled();
    }
    fireEvent.click(screen.getByRole("button", { name: "送信" }));
    expect(await screen.findByRole("status")).toHaveTextContent("送信済");
    update(makeView({ public_chat: [line, { ...next, author_id: "p0" }] }));
    expect(text).toHaveValue("");
    fireEvent.click(screen.getByRole("button", { name: "m1をお気に入りに追加" }));
    fireEvent.click(screen.getByRole("button", { name: "m1をお気に入りから外す" }));
    expect(vi.mocked(playCue).mock.calls).toEqual([["own"], ["bookmark"]]);
  });
});
