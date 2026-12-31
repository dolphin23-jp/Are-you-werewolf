import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GameSound, SoundButton } from "../sound/GameSound";
import { playCue, setHidden, setMusic, unlockSound, useSound } from "../sound/audio";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../sound/audio", async importOriginal => ({
  ...await importOriginal<typeof import("../sound/audio")>(),
  playCue: vi.fn(), setMusic: vi.fn(), setHidden: vi.fn(), unlockSound: vi.fn(),
}));

const update = (changes: Parameters<typeof makeView>[0]) =>
  act(() => useGameStore.setState({ screen: "main", view: makeView(changes) }));

describe("Hall sound and motion", () => {
  afterEach(() => {
    cleanup();
    useGameStore.getState().reset();
    useSound.setState(useSound.getInitialState());
    localStorage.clear();
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  it("opens settings silently and persists volume, mute and reduced motion", () => {
    render(<><GameSound /><SoundButton floating /></>);
    fireEvent.click(screen.getByRole("button", { name: "音と演出" }));
    expect(unlockSound).not.toHaveBeenCalled();
    const bgm = screen.getByLabelText("BGM");
    fireEvent.change(bgm, { target: { value: "34" } });
    fireEvent.change(screen.getByLabelText("効果音"), { target: { value: "62" } });
    fireEvent.click(screen.getByText("すべて消音"));
    expect(bgm).toBeDisabled();
    fireEvent.click(screen.getByText("演出の動きを減らす"));
    expect(document.documentElement.dataset.motion).toBe("reduced");
    expect(JSON.parse(localStorage.getItem("werewolf.sound.v1")!)).toEqual({
      music: 34, effects: 62, muted: true, reduced: true,
    });
  });

  it("does not replay cues for polls, countdowns or selection clicks", () => {
    render(<><GameSound /><button className="ritual-submit">投票</button></>);
    update({ phase: "discussion" });
    expect(playCue).not.toHaveBeenCalled(); // first chat line has its own sound
    update({ awaiting_your_speech: true, speech_wait_token: "abc" });
    update({ awaiting_your_speech: true, speech_wait_token: "abc", speech_wait_remaining_seconds: 15 });
    expect(playCue).toHaveBeenCalledWith("turn");
    update({ phase: "voting" });
    update({ phase: "voting" });
    fireEvent.click(screen.getByText("投票"));
    expect(playCue).toHaveBeenCalledTimes(2);
    expect(playCue).toHaveBeenLastCalledWith("voting");
    expect(setMusic).toHaveBeenLastCalledWith("midnight");
  });

  it("separates submissions from results and cancels stale transitions", () => {
    vi.useFakeTimers();
    render(<GameSound />);
    update({ phase: "voting" });
    update({ phase: "runoff", vote_round: 2 });
    act(() => vi.advanceTimersByTime(400));
    expect(playCue).toHaveBeenLastCalledWith("runoff");
    update({ phase: "vote_result", vote_round: 2 });
    act(() => vi.advanceTimersByTime(100));
    expect(playCue).not.toHaveBeenCalledWith("verdict");
    update({ phase: "night" });
    act(() => vi.advanceTimersByTime(500));
    expect(playCue).not.toHaveBeenCalledWith("verdict");
    expect(playCue).toHaveBeenLastCalledWith("night");
  });

  it("recognizes an automatic night and uses the public morning announcement only", () => {
    vi.useFakeTimers();
    render(<GameSound />);
    update({ phase: "vote_result" });
    const players = makeView().players;
    players[3].death_cause = "night_death";
    update({ phase: "dawn", players });
    expect(playCue).toHaveBeenLastCalledWith("night");
    act(() => vi.advanceTimersByTime(950));
    expect(playCue).toHaveBeenLastCalledWith("loss");
    expect(setMusic).toHaveBeenLastCalledWith("council");
    update({ day: 2, phase: "dawn", players });
    expect(playCue).toHaveBeenLastCalledWith("dawn");
    update({ day: 2, phase: "game_over", winner: "fox" });
    expect(playCue).toHaveBeenLastCalledWith("fox");
  });

  it("pauses the mixer when leaving and detaches all listeners on unmount", () => {
    const { unmount } = render(<GameSound />);
    window.dispatchEvent(new Event("pagehide"));
    expect(setHidden).toHaveBeenLastCalledWith(true);
    window.dispatchEvent(new Event("pageshow"));
    expect(setHidden).toHaveBeenLastCalledWith(false);
    unmount();
    vi.mocked(setHidden).mockClear();
    window.dispatchEvent(new Event("pagehide"));
    expect(setHidden).not.toHaveBeenCalled();
  });
});
