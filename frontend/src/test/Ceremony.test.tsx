import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ROLE_LABELS, type RoleName } from "../api/types";
import { GameOverScreen } from "../components/screens/GameOverScreen";
import { RoleRevealScreen } from "../components/screens/RoleRevealScreen";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

describe("role card and verdict", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
  });

  it("waits without drawing a role or its faction", () => {
    useGameStore.setState({ view: makeView({ your_role: null }) });
    const { container } = render(<RoleRevealScreen />);
    expect(screen.getByRole("status")).toHaveTextContent("役職を確認");
    expect(container.querySelector("svg")).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it.each(Object.keys(ROLE_LABELS) as RoleName[])("reveals %s and enters the game in one action", (role) => {
    useGameStore.setState({
      screen: "role-reveal",
      view: makeView({ your_role: role, allies: ["p1"] }),
    });
    const { container } = render(<RoleRevealScreen />);
    expect(screen.getByText(ROLE_LABELS[role])).toBeVisible();
    expect(container.querySelector("svg")).toHaveAttribute("data-emblem", role);
    expect(container.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
    if (role === "werewolf" || role === "freemason") expect(screen.getByText("Hanako")).toBeVisible();
    else expect(screen.queryByText("Hanako")).toBeNull();
    if (role === "madman") expect(screen.getByText("人狼陣営")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "はじめる" }));
    expect(useGameStore.getState().screen).toBe("main");
  });

  it("does not expose a verdict or any final review while the game is running", () => {
    useGameStore.setState({ view: makeView({ phase: "voting", winner: "fox" }) });
    const { container } = render(<GameOverScreen />);
    expect(container).toBeEmptyDOMElement();
  });

  it.each([
    ["village", "villager", "村人陣営の勝利"],
    ["werewolf", "werewolf", "人狼陣営の勝利"],
    ["fox", "fox", "妖狐陣営の勝利"],
    [null, "draw", "引き分け"],
  ] as const)("matches the public outcome for %s and allows an immediate rematch", (winner, emblem, title) => {
    useGameStore.setState({
      screen: "main",
      view: makeView({ phase: "game_over", winner, is_draw: !winner }),
    });
    const { container } = render(<GameOverScreen />);
    expect(screen.getByRole("heading", { name: title })).toBeVisible();
    expect(container.querySelector("svg")).toHaveAttribute("data-emblem", emblem);
    expect(screen.getByRole("button", { name: "全員の役職を見る" })).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(screen.getByRole("button", { name: "もう一度遊ぶ" }));
    expect(useGameStore.getState().screen).toBe("welcome");
  });
});
