import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { request } from "../api/pages";
import { createGame } from "../api/client";
import { WelcomeScreen } from "../components/screens/WelcomeScreen";
import { GameOverScreen } from "../components/screens/GameOverScreen";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/pages", () => ({ request: vi.fn() }));

describe("Pages game modes", () => {
  afterEach(() => {
    act(() => useGameStore.getState().reset());
    window.history.replaceState(null, "", "/");
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.resetAllMocks();
  });

  it("keeps the server interface unchanged even with a history link", async () => {
    window.history.replaceState(null, "", "/?mode=history");
    render(<WelcomeScreen />);
    expect(screen.queryByText("検証モック")).not.toBeInTheDocument();
    const fetch = vi.fn().mockResolvedValue({ ok: true, status: 204 });
    vi.stubGlobal("fetch", fetch);
    await createGame("テスト", 0, "history");
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ human_name: "テスト", seed: 0 });
  });

  it("defaults to a standard match and ignores a seed left in history mode", async () => {
    vi.stubEnv("MODE", "pages");
    vi.mocked(request).mockRejectedValue(new Error("テスト終了"));
    render(<WelcomeScreen />);
    const standard = screen.getByRole("button", { name: "通常対戦" });
    expect(standard).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "検証モック" }));
    fireEvent.change(screen.getByLabelText("シード値（任意）"), { target: { value: "123" } });
    fireEvent.click(standard);
    fireEvent.click(screen.getByText("ゲームを始める"));
    await screen.findByRole("alert");
    expect(JSON.parse(vi.mocked(request).mock.calls[0][1])).toEqual({
      human_name: "あなた", mode: "standard",
    });
  });

  it("preselects history from the URL, rejects invalid seeds, accepts 0 and leaves blank random", async () => {
    vi.stubEnv("MODE", "pages");
    vi.mocked(request).mockRejectedValue(new Error("テスト終了"));
    window.history.replaceState(null, "", "/?mode=history&seed=42");
    render(<WelcomeScreen />);
    const seed = screen.getByLabelText("シード値（任意）");
    expect(seed).toHaveValue("42");
    const start = screen.getByText("ゲームを始める");
    for (const value of ["2147483648", "-2", "2.5", "1e5"]) {
      fireEvent.change(seed, { target: { value } });
      fireEvent.click(start);
      expect(screen.getByRole("alert")).toHaveTextContent(/整数/);
    }
    expect(request).not.toHaveBeenCalled();
    for (const value of ["0", "2147483647", ""]) {
      fireEvent.change(seed, { target: { value } });
      fireEvent.click(start);
      await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("テスト終了"));
      const body = JSON.parse(vi.mocked(request).mock.calls.at(-1)![1]);
      expect(body.mode).toBe("history");
      expect(body.seed).toBe(value === "" ? undefined : Number(value));
    }
  });

  it("loads the final audit only on demand and filters actions by day", async () => {
    vi.stubEnv("MODE", "pages");
    vi.mocked(request).mockResolvedValue({ mock_decisions: [
      { day: 0, phase: "night", actor: "p1", target: "p2", action: "divine", round: 0, reason: "初日の占い" },
      { day: 2, phase: "voting", actor: "p2", target: "p3", action: "vote", round: 1,
        inference: "残り3吊り、推定2狼", reason: "古い形式", support: "前回2票", opposition: "占いで白", judgment: "投票宣言を維持" },
      { day: 2, phase: "runoff", actor: "p2", target: "p1", action: "vote", round: 2, reason: "再投票の理由" },
    ] });
    useGameStore.setState({ view: makeView({ phase: "game_over", mock_mode: "history", mock_seed: 0 }) });
    render(<GameOverScreen />);
    expect(screen.getByText("0")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "同じ配役で試す" })).toHaveAttribute("href", "?mode=history&seed=0");
    expect(request).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("投票・夜の行動の理由を見る"));
    await screen.findByText("再投票の理由");
    expect(screen.getByText("残り3吊り、推定2狼")).toBeInTheDocument();
    expect(screen.getByText("支持材料").nextElementSibling).toHaveTextContent("前回2票");
    expect(screen.getByText("反対材料").nextElementSibling).toHaveTextContent("占いで白");
    expect(screen.getByText("最終判断").nextElementSibling).toHaveTextContent("投票宣言を維持");
    expect(screen.queryByText("古い形式")).toBeNull();
    expect(request).toHaveBeenCalledWith("/api/games/s1/debug", "{}");
    expect(screen.getByText("投票（2回目）")).toBeInTheDocument();
    expect(screen.getByText("Jiro → Hanako")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "0" } });
    expect(screen.getByText("初日の占い")).toBeInTheDocument();
    expect(screen.queryByText("再投票の理由")).not.toBeInTheDocument();
    expect(request).toHaveBeenCalledTimes(1);
  });
});
