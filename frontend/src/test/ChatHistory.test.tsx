import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sendChat } from "../api/client";
import type { ChatMessage, GameView } from "../api/types";
import { ChatPanel } from "../components/panels/ChatPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({
  sendChat: vi.fn(), passDiscussionTurn: vi.fn(), controlDiscussion: vi.fn(),
}));

const first = { ...makeView().public_chat[0], content: "初日のＣＯは早かった" };
const second = { ...first, message_id: "m2", author_id: "p2", content: "初日は様子見" };
const third = { ...first, message_id: "m3", content: "今日は投票する", day: 2 };
const secret: ChatMessage = { ...second, message_id: "m4", channel: "wolf", content: "夜の相談" };
function load(overrides: Partial<GameView> = {}) {
  const view = makeView({ day: 2, public_chat: [first, second, third], ...overrides });
  act(() => useGameStore.setState({ sessionId: view.session_id, view }));
}
function click(name: string) {
  fireEvent.click(screen.getByRole("button", { name }));
}

describe("Speech history", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    sessionStorage.clear();
    vi.clearAllMocks();
  });

  it("combines a day, speaker and normalized search and restores them after inspecting a seat", () => {
    load();
    const inspect = vi.fn();
    const { container, rerender } = render(<ChatPanel onInspect={inspect} />);
    click("1日目");
    fireEvent.change(screen.getByLabelText("発言者で絞り込む"), { target: { value: "p1" } });
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "co" } });
    expect(screen.getByText(first.content)).toBeVisible();
    expect(screen.queryByText(second.content)).toBeNull();
    expect(screen.queryByText(third.content)).toBeNull();
    const log = container.querySelector(".chat-panel__log")!;
    Object.defineProperty(log, "scrollHeight", { value: 600 });
    fireEvent.scroll(log, { target: { scrollTop: 105 } });
    click("Hanako");
    expect(inspect).toHaveBeenCalledWith("p1");
    rerender(<ChatPanel expanded={false} />);
    rerender(<ChatPanel onInspect={inspect} />);
    expect(container.querySelector(".chat-panel__log")!.scrollTop).toBe(105);
    expect(screen.getByRole("searchbox")).toHaveValue("co");
    expect(screen.getByLabelText("発言者で絞り込む")).toHaveValue("p1");
    expect(screen.getByRole("button", { name: "1日目", pressed: true })).toBeVisible();
  });

  it("requires an explicit return to live discussion before quoting a past message", async () => {
    load();
    render(<ChatPanel />);
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "もう少し詳しく" } });
    click("1日目");
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.getByText(/1日目の過去ログ/)).toBeVisible();
    fireEvent.keyDown(screen.getByRole("searchbox"), { key: "Enter" });
    expect(sendChat).not.toHaveBeenCalled();
    click("m1を今日に引用");
    expect(screen.getByText(/返信先.*1日目/)).toBeVisible();
    expect(screen.getByRole("textbox")).toHaveFocus();
    expect(screen.getByRole("textbox")).toHaveValue("もう少し詳しく");
    expect(sendChat).not.toHaveBeenCalled();
    click("送信");
    await waitFor(() => expect(sendChat).toHaveBeenCalledWith("s1", "もう少し詳しく", "public", "m1", first.content, []));
  });

  it("compares exactly two messages from different days without mixing channels", () => {
    load({ your_role: "werewolf", private_chat: [secret] });
    const { container } = render(<ChatPanel />);
    click("1日目");
    click("m1を比較に追加");
    click("2日目");
    click("m3を比較に追加");
    const sheet = container.querySelector("dialog")!;
    expect(sheet).toHaveTextContent("1日目 · Hanako");
    expect(sheet).toHaveTextContent(first.content);
    expect(sheet).toHaveTextContent("2日目 · Hanako");
    expect(sheet).toHaveTextContent(third.content);
    expect(sheet).not.toHaveTextContent(secret.content);
    fireEvent(sheet, new Event("cancel"));
    click("全日程");
    expect(screen.getByRole("button", { name: "m2を比較に追加" })).toBeDisabled();
    click("人狼チャット");
    expect(screen.queryByText("比較を解除")).toBeNull();
    expect(screen.queryByText(first.content)).toBeNull();
    expect(screen.getByText(secret.content)).toBeVisible();
  });

  it("keeps bookmarks by channel and game, without writing private text to storage", () => {
    load({ your_role: "werewolf", private_chat: [secret] });
    const chat = render(<ChatPanel />);
    click("m1をお気に入りに追加");
    click("人狼チャット");
    click("m4をお気に入りに追加");
    expect(JSON.stringify(sessionStorage)).not.toContain(secret.content);
    chat.unmount();
    render(<ChatPanel />);
    click("お気に入りのみ");
    expect(screen.getByText(first.content)).toBeVisible();
    expect(screen.queryByText(second.content)).toBeNull();
    expect(screen.queryByText(secret.content)).toBeNull();
    load({ session_id: "s2", your_role: "werewolf", private_chat: [secret] });
    click("お気に入りのみ");
    expect(screen.getByText("条件に合う発言はありません")).toBeVisible();
  });

  it("keeps private quotes private and discards a private draft when access changes", () => {
    const leak = { ...third, reply_to: secret.message_id, quote: secret.content };
    load({ your_role: "werewolf", public_chat: [leak], private_chat: [secret] });
    render(<ChatPanel />);
    expect(screen.queryByText(secret.content)).toBeNull();
    click("人狼チャット");
    click("1日目");
    click("m4を今日に引用");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "秘密の返信" } });
    click("全体チャット");
    expect(screen.getByRole("textbox")).toHaveValue("");
    expect(screen.queryByText(/返信先/)).toBeNull();
    click("人狼チャット");
    expect(screen.getByRole("textbox")).toHaveValue("秘密の返信");
    load({ your_role: "villager", private_chat: [secret] });
    expect(screen.getByRole("textbox")).toHaveValue("");
    expect(screen.queryByText(secret.content)).toBeNull();
    expect(screen.queryByText("人狼チャット")).toBeNull();
    expect(sendChat).not.toHaveBeenCalled();
  });

  it("displays dawn deaths and private messages on the morning after the night", () => {
    const players = makeView().players;
    players[3] = { ...players[3], death_day: 1, death_cause: "night_death" };
    load({ day: 1, phase: "dawn", players, your_role: "werewolf", public_chat: [first],
      private_chat: [secret, { ...secret, message_id: "m5", phase: "dawn", content: "朝の相談" }] });
    render(<ChatPanel />);
    click("2日目");
    expect(screen.getByText(/Saburoが死体/)).toBeVisible();
    click("人狼チャット");
    click("2日目");
    expect(screen.getByText("朝の相談")).toBeVisible();
    expect(screen.queryByText("夜の相談")).toBeNull();
    click("1日目");
    expect(screen.getByText("夜の相談")).toBeVisible();
    expect(screen.queryByText("朝の相談")).toBeNull();
  });

  it("shows a past source as read-only and leaves the user’s next selection alone on a new day", () => {
    load();
    const focus = { id: "m1" };
    const { container } = render(<ChatPanel focusMessage={focus} />);
    expect(container.querySelector("#chat-m1")).toHaveClass("chat-message--highlighted");
    expect(screen.queryByRole("textbox")).toBeNull();
    click("最新に戻る");
    load({ day: 3 });
    expect(screen.getByRole("button", { name: "全日程", pressed: true })).toBeVisible();
    expect(screen.getByRole("textbox")).toBeEnabled();
  });

  it("leaves the private log readable for a dead member without enabling send or quotations", () => {
    const players = makeView().players;
    players[0] = { ...players[0], alive: false, death_cause: "executed", death_day: 1 };
    load({ players, your_role: "freemason", private_chat: [{ ...secret, channel: "freemason" }] });
    render(<ChatPanel />);
    click("共有者チャット");
    expect(screen.getByText(secret.content)).toBeVisible();
    expect(screen.queryByRole("button", { name: "m4を今日に引用" })).toBeNull();
    expect(screen.getByRole("button", { name: "共有者に送信" })).toBeDisabled();
    expect(screen.getByRole("textbox")).toBeDisabled();
  });

  it("does not label a speaker white when there are conflicting public claims", () => {
    load({ public_chat: [first], public_result_claims: [
      { day: 1, result_type: "seer", claimant_id: "p2", target_id: "p1", is_werewolf: true },
      { day: 1, result_type: "seer", claimant_id: "p3", target_id: "p1", is_werewolf: false },
    ] });
    render(<ChatPanel />);
    expect(screen.getByText("白・黒両判定")).toBeVisible();
    expect(screen.getByRole("button", { name: "Hanako" })).not.toHaveClass("player-name--white");
  });
});
