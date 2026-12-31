import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { controlDiscussion, sendChat } from "../api/client";
import { ChatPanel } from "../components/panels/ChatPanel";
import { COPanel } from "../components/panels/COPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({
  controlDiscussion: vi.fn(), passDiscussionTurn: vi.fn(), sendChat: vi.fn(),
}));

describe("Pages discussion actions", () => {
  afterEach(() => {
    act(() => useGameStore.getState().reset());
    vi.unstubAllEnvs();
    vi.clearAllMocks();
  });

  it("stops at the last speech and allows stepping when a reply is queued", async () => {
    vi.stubEnv("MODE", "pages");
    const view = makeView({ discussion_paused: true, discussion_progress: { spoken: 19, total: 19 } });
    useGameStore.setState({ sessionId: "s1", view });
    render(<ChatPanel />);
    const next = () => screen.getByRole("button", { name: "次の1発言" });
    expect(next()).toBeDisabled();
    expect(screen.getByText("全員の発言が終了しました")).toBeInTheDocument();
    act(() => useGameStore.setState({ view: { ...view, discussion_progress: { spoken: 19, total: 20 } } }));
    fireEvent.click(next());
    await waitFor(() => expect(controlDiscussion).toHaveBeenCalledWith("s1", "step"));
  });

  it("only drafts legal wolf proposals, and sends them privately on confirmation", async () => {
    const view = makeView({ your_role: "werewolf", allies: ["p1"], mock_mode: "history" });
    useGameStore.setState({ sessionId: "s1", view });
    render(<ChatPanel />);
    expect(screen.queryByLabelText("襲撃の相談")).toBeNull();
    fireEvent.click(screen.getByText("人狼チャット"));
    const select = screen.getByLabelText("襲撃の相談");
    expect(screen.getAllByRole("option").map(o => o.textContent)).toEqual(["提案を下書き", "Jiro", "提案を撤回"]);
    fireEvent.change(select, { target: { value: "襲撃先：Jiro" } });
    expect(sendChat).not.toHaveBeenCalled();
    expect(select).toBeDisabled();
    fireEvent.click(screen.getByText("人狼に送信"));
    await waitFor(() => expect(sendChat).toHaveBeenCalledWith("s1", "襲撃先：Jiro", "wolf", undefined, undefined, []));
  });

  it("lets the author check an accepted proposal, cancel or publicly retract it", async () => {
    const view = makeView({
      mock_mode: "history", mock_proposal: "p2",
      mock_notice: { message_id: "m1", text: "吊り提案 → Jiro" },
      public_chat: [{ ...makeView().public_chat[0], author_id: "p0", content: "指定：Jiro" }],
    });
    useGameStore.setState({ sessionId: "s1", view, playerNames: { p2: "Jiro" } });
    render(<><COPanel onMessage={vi.fn()} /><ChatPanel /></>);
    expect(screen.getByText(/手帳に反映/)).toHaveTextContent("吊り提案 → Jiro");
    const retract = screen.getByLabelText("吊り提案を撤回");
    fireEvent.click(retract);
    fireEvent.click(screen.getByText("戻る"));
    expect(sendChat).not.toHaveBeenCalled();
    fireEvent.click(retract);
    fireEvent.click(screen.getByText("撤回を発言"));
    await waitFor(() => expect(sendChat).toHaveBeenCalledWith("s1", "吊り先を撤回します。"));
    expect(screen.queryByText("撤回を発言")).toBeNull();
  });
});
