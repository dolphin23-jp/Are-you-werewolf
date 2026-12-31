import { create } from "zustand";

export interface Preferences {
  music: number;
  effects: number;
  muted: boolean;
  reduced: boolean;
}
const storageKey = "werewolf.sound.v1";
const defaults: Preferences = { music: 24, effects: 46, muted: false, reduced: false };

function preferences(): Preferences {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? "{}");
    const level = (value: unknown, fallback: number) =>
      typeof value === "number" ? Math.max(0, Math.min(100, Math.round(value))) : fallback;
    return {
      music: level(saved.music, defaults.music),
      effects: level(saved.effects, defaults.effects),
      muted: saved.muted === true,
      reduced: saved.reduced === true,
    };
  } catch {
    return defaults;
  }
}

export const useSound = create<Preferences>(() => preferences());
export function changeSound(patch: Partial<Preferences>) {
  useSound.setState(patch);
  try {
    localStorage.setItem(storageKey, JSON.stringify(useSound.getState()));
  } catch { /* Still usable when the browser disables storage. */ }
}

// Sample, relative gain, playback rate. Keep frequent sounds short and quiet.
const cues = {
  tap: ["token", .36, 1.42], page: ["paper", .82, 1.35],
  inspect: ["token", .62, .88], target: ["token", .86, 1.14],
  speak: ["token", .32, 1.64], own: ["paper", .72, 1.65],
  whisper: ["paper", .6, 1.15], bookmark: ["token", .68, 1.8],
  turn: ["glass", .53, 1.34], mention: ["glass", .32, 1.5], claim: ["glass", .4, 1.1],
  reveal: ["glass", .78, .89], discussion: ["paper", 1, .94],
  voting: ["gavel", .88, .85], runoff: ["impact", .72, 1.28],
  vote: ["gavel", .95, 1.2], verdict: ["impact", .82, .96],
  night: ["wolf", .66, 1], dawn: ["bell", .65, 1.14], loss: ["bell", .74, .84],
  divine: ["glass", .88, 1.18], guard: ["bell", .59, 1.6], attack: ["impact", 1, 1.5],
  village: ["bell", .8, 1.24], werewolf: ["wolf", .87, .92], fox: ["glass", .92, .71],
  draw: ["gavel", .65, .71], error: ["gavel", .55, .65],
} as const;
export type Cue = keyof typeof cues;
export type Music = "council" | "midnight";
type Clip = Music | (typeof cues)[Cue][0];

interface Mixer {
  context: AudioContext;
  music: GainNode;
  effects: GainNode;
  buffers: Map<Clip, Promise<AudioBuffer>>;
}
interface Track {
  name: Music;
  source: AudioBufferSourceNode;
  fade: GainNode;
}

let mixer: Mixer | undefined;
let current: Track | undefined;
let wanted: Music = "council";
let loading: Music | undefined;
let hidden = false;
let lastTap = -Infinity;
let lastSpeech = -Infinity;
let version = 0;
let ambience: GainNode | undefined;

function clip(bus: Mixer, name: Clip) {
  const cached = bus.buffers.get(name);
  if (cached) return cached;
  const url = import.meta.env.BASE_URL + "sound/" + name + ".mp3";
  const pending = fetch(url).then(response => {
    if (!response.ok) throw new Error("Audio unavailable");
    return response.arrayBuffer();
  }).then(bytes => bus.context.decodeAudioData(bytes));
  bus.buffers.set(name, pending);
  // A failed download must not break play or poison subsequent requests.
  void pending.catch(() => bus.buffers.delete(name));
  return pending;
}

function level(node: GainNode, value: number, seconds = .018) {
  const now = node.context.currentTime;
  node.gain.cancelScheduledValues(now);
  node.gain.setTargetAtTime(value, now, seconds);
}

function startMusic() {
  const bus = mixer;
  const { muted, music } = useSound.getState();
  const name = wanted;
  if (!bus || hidden || muted || !music || current?.name === name || loading === name) return;
  loading = name;
  void clip(bus, name).then(buffer => {
    if (mixer !== bus || wanted !== name || current?.name === name || hidden) return;
    if (useSound.getState().muted || !useSound.getState().music) return;
    const { context } = bus;
    const source = context.createBufferSource();
    const fade = context.createGain();
    source.buffer = buffer;
    source.loop = true;
    source.connect(fade).connect(bus.music);
    fade.gain.value = 0;
    source.start();
    level(fade, 1, .32);
    if (current) {
      level(current.fade, 0, .24);
      current.source.stop(context.currentTime + 1.4);
    }
    current = { name, source, fade };
  }).catch(() => { /* Audio is optional on slow or unsupported clients. */ })
    .finally(() => { if (loading === name) loading = undefined; });
}

export function setMusic(name: Music) {
  wanted = name;
  startMusic();
}

function syncVolume() {
  if (!mixer) return;
  const { muted, music, effects } = useSound.getState();
  const quiet = muted || hidden;
  if (quiet || !effects) {
    version++;
    // A long cue must not come back after unmuting or switching tabs.
    mixer.effects.disconnect();
    mixer.effects = mixer.context.createGain();
    mixer.effects.gain.value = 0;
    mixer.effects.connect(mixer.context.destination);
    ambience = undefined;
  }
  level(mixer.music, quiet ? 0 : music / 100);
  level(mixer.effects, quiet ? 0 : effects / 100);
  startMusic();
}
useSound.subscribe(syncVolume);

// Call synchronously from a user gesture, including on iOS.
export function unlockSound() {
  const { muted, effects, music } = useSound.getState();
  if (hidden || muted || !(effects || music) || !window.AudioContext) return;
  try {
    if (!mixer) {
      const context = new AudioContext();
      const channel = () => {
        const gain = context.createGain();
        gain.gain.value = 0;
        gain.connect(context.destination);
        return gain;
      };
      mixer = { context, music: channel(), effects: channel(), buffers: new Map() };
      syncVolume();
      if (effects) {
        for (const sample of new Set(Object.values(cues).map(c => c[0]))) {
          void clip(mixer, sample);
        }
      }
    }
    if (mixer.context.state !== "running") void mixer.context.resume().catch(() => {});
    startMusic();
  } catch { /* Browser audio policy or unavailable audio device. */ }
}

export function setHidden(value: boolean) {
  if (hidden === value) return;
  hidden = value;
  syncVolume();
  if (!mixer) return;
  if (hidden) {
    void mixer.context.suspend().catch(() => {});
  } else {
    void mixer.context.resume().catch(() => {});
  }
}

export function playCue(cue: Cue) {
  const bus = mixer;
  const { muted, effects } = useSound.getState();
  if (!bus || muted || !effects || hidden) return;

  const started = performance.now();
  if (cue === "tap" && started - lastTap < 90) return;
  if (cue === "tap") lastTap = started;
  const speech = cue === "speak" || cue === "whisper" || cue === "claim" || cue === "mention";
  if (speech && started - lastSpeech < 430) return;
  if (cue === "turn" && started - lastSpeech < 200) return;
  if (speech || cue === "turn") lastSpeech = started;

  const [sample, gain, rate] = cues[cue];
  const ticket = version;
  void clip(bus, sample).then(buffer => {
    // Discard cues which arrived after their interaction or in a previous tab state.
    if (ticket !== version || performance.now() - started > 750) return;
    const { context } = bus;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    const volume = context.createGain();
    volume.gain.value = gain;
    source.connect(volume).connect(bus.effects);
    if (buffer.duration / rate > 1.8) {
      if (ambience) level(ambience, 0, .09);
      ambience = volume;
      source.onended = () => { if (ambience === volume) ambience = undefined; };
    }
    source.start();
  }).catch(() => {});
}
