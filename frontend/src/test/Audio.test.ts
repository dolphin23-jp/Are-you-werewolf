import { afterEach, describe, expect, it, vi } from "vitest";

function installAudio() {
  const starts: { name: string; loop: boolean }[] = [];
  const stop = vi.fn();
  const resume = vi.fn(async () => undefined);
  const suspend = vi.fn(async () => undefined);
  const fetch = vi.fn(async (url: string) => ({ ok: true, arrayBuffer: async () => url.split("/").at(-1) }));
  vi.stubGlobal("fetch", fetch);
  class Context {
    currentTime = 0;
    state = "running";
    resume = resume;
    suspend = suspend;
    decodeAudioData = async (name: string) => ({ name, duration: 1 });
    createGain() {
      return {
        context: this, gain: { value: 0, cancelScheduledValues: vi.fn(), setTargetAtTime: vi.fn() },
        disconnect: vi.fn(), connect: vi.fn(),
      };
    }
    createBufferSource() {
      return {
        buffer: { name: "" }, playbackRate: { value: 1 }, loop: false,
        connect: (node: GainNode) => node,
        start() { starts.push({ name: this.buffer.name, loop: this.loop }); },
        stop,
      };
    }
  }
  vi.stubGlobal("AudioContext", Context);
  return { starts, stop, suspend, resume, fetch };
}

const flush = () => new Promise(resolve => setTimeout(resolve, 0));

describe("Web Audio mixer", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.resetModules();
    localStorage.clear();
  });

  it("waits for activation, skips muted downloads and crossfades only the current scene", async () => {
    const { starts, fetch, stop } = installAudio();
    const { setMusic, changeSound, unlockSound } = await import("../sound/audio");
    setMusic("midnight");
    changeSound({ muted: true });
    unlockSound();
    expect(fetch).not.toHaveBeenCalled();
    changeSound({ muted: false, effects: 0 });
    unlockSound();
    setMusic("council");
    await flush();
    expect(starts).toEqual([{ name: "council.mp3", loop: true }]);
    setMusic("midnight");
    setMusic("midnight");
    await flush();
    expect(starts.at(-1)).toEqual({ name: "midnight.mp3", loop: true });
    expect(stop).toHaveBeenCalledOnce();
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("drops delayed sounds while muted or hidden and throttles a burst of arrivals", async () => {
    const { starts, suspend, resume } = installAudio();
    const { changeSound, unlockSound, playCue, setHidden } = await import("../sound/audio");
    changeSound({ music: 0 });
    unlockSound();
    playCue("loss");
    changeSound({ muted: true });
    playCue("vote");
    changeSound({ muted: false });
    playCue("night");
    setHidden(true);
    playCue("turn");
    setHidden(false);
    playCue("speak");
    playCue("speak");
    playCue("claim");
    await flush();
    expect(starts).toEqual([{ name: "token.mp3", loop: false }]);
    expect(suspend).toHaveBeenCalledOnce();
    expect(resume).toHaveBeenCalledOnce();
  });

  it("ignores damaged saved preferences and tolerates missing audio support", async () => {
    vi.stubGlobal("AudioContext", undefined);
    localStorage.setItem("werewolf.sound.v1", "{");
    const { useSound, unlockSound, playCue } = await import("../sound/audio");
    expect(useSound.getState()).toMatchObject({ muted: false, reduced: false });
    unlockSound();
    playCue("attack");
  });
});
