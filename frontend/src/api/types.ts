export type Phase =
  | "waiting"
  | "night"
  | "dawn"
  | "discussion"
  | "voting"
  | "runoff"
  | "vote_result"
  | "game_over";

export type RoleName =
  | "villager"
  | "werewolf"
  | "madman"
  | "seer"
  | "medium"
  | "hunter"
  | "fox"
  | "freemason";

export type Team = "village" | "werewolf" | "fox";

export type DeathCause = "executed" | "attacked" | "cursed" | "night_death" | "first_victim";

export type ChatChannel = "public" | "wolf" | "freemason";

export interface PublicPlayer {
  player_id: string;
  name: string;
  alive: boolean;
  death_cause: DeathCause | null;
  death_day: number | null;
}

export interface ChatMessage {
  message_id: string;
  author_id: string;
  content: string;
  channel: ChatChannel;
  day: number;
  phase?: Phase | null;
  reply_to: string | null;
  quote: string | null;
  references?: string[];
}

export interface PendingQuestion {
  asker: string;
  target: string;
  question: string;
  source_message_id: string;
  day: number;
  topic?: string;
}

export interface FreemasonPartnerClaim {
  claimant_id: string;
  partner_id: string;
  day: number;
  confirmed: boolean;
}

export interface DivineResult {
  seer_id: string;
  target_id: string;
  day: number;
  is_werewolf: boolean;
}

export interface MediumResult {
  medium_id: string;
  target_id: string;
  day: number;
  is_werewolf: boolean;
}

export interface CoDeclarationRecord {
  player_id: string;
  claimed_role: RoleName;
  day: number;
  /** The chat message this claim was made in. Present since the backend
   * started deriving claims from structured speech events. */
  source_message_id?: string;
}

export interface PublicResultClaimRecord {
  claimant_id: string;
  result_type: "seer" | "medium";
  target_id: string;
  is_werewolf: boolean;
  /** When it was published. */
  day: number;
  source_message_id?: string;
  /** Which night/day the result is *about*. Null when the claimant never said,
   * in which case readers fall back to the night before publication. */
  referenced_day?: number | null;
}

export type SpeechEventType =
  | "role_claim"
  | "role_retraction"
  | "role_switch"
  | "ability_result"
  | "result_retraction"
  | "result_correction"
  | "partner_claim"
  | "fact_correction"
  | "accusation"
  | "defense"
  | "vote_intention"
  | "question"
  | "agreement"
  | "disagreement";

/** Append-only record of every public claim. `co_declarations` and
 * `public_result_claims` are views derived from this. */
export interface SpeechEventRecord {
  event_id: string;
  source_message_id: string;
  actor_id: string;
  event_type: SpeechEventType;
  day: number;
  target_id: string | null;
  role: RoleName | null;
  result_is_werewolf: boolean | null;
  referenced_day: number | null;
  confidence: number;
}

export interface VoteRecordEntry {
  voter_id: string;
  target_id: string;
  day: number;
  round: number;
}

export interface GuardRecord {
  hunter_id: string;
  target_id: string;
  day: number;
}

export interface PackTarget {
  wolf_id: string;
  target_id: string;
  day: number;
}

export interface GameView {
  outgoing_questions?: { target: string; source: string }[];
  counsel?: {
    day: number;
    reveal: string;
    vote: string | null;
    question: string | null;
    avoid: string[];
    bluff: string | null;
    notes: Record<number, string[]>;
  };
  mock_mode?: "history";
  mock_seed?: number;
  mock_proposal?: string | null;
  mock_notice?: { message_id: string; text: string } | null;
  session_id: string;
  phase: Phase;
  day: number;
  /** Night zero precedes the first discussion. Null until the first dawn. */
  last_resolved_night?: number | null;
  vote_round: number;
  /** In a runoff, the only players who may be voted for. Empty in an
   * ordinary round, meaning anyone alive is eligible. */
  runoff_candidates: string[];
  your_player_id: string;
  your_role: RoleName | null;
  allies: string[];
  players: PublicPlayer[];
  public_chat: ChatMessage[];
  private_chat: ChatMessage[];
  pending_questions: PendingQuestion[];
  awaiting_your_speech: boolean;
  speech_wait_remaining_seconds: number;
  speech_wait_token: string | null;
  discussion_progress: { spoken: number; total: number };
  discussion_paused: boolean;
  /** True once this game's AI hit its spend cap (WEREWOLF_SESSION_MAX_COST_USD).
   * The AI seats have stopped speaking, voting and acting, so the game will not
   * progress past whatever they still owed. */
  ai_budget_exhausted: boolean;
  /** Estimated USD this game's AI has spent so far. Null when the provider does
   * not price its calls (the free offline providers). */
  ai_cost_usd: number | null;
  your_divine_results: DivineResult[];
  your_medium_results: MediumResult[];
  your_guard_records?: GuardRecord[];
  /** Last suggestion per pack member and night, distinct from the actual target. */
  your_pack_candidates?: PackTarget[];
  your_pack_attacks?: PackTarget[];
  co_declarations: CoDeclarationRecord[];
  freemason_partner_claims: FreemasonPartnerClaim[];
  public_result_claims?: PublicResultClaimRecord[];
  speech_events?: SpeechEventRecord[];
  vote_history: VoteRecordEntry[];
  first_victim_id?: string | null;
  has_voted_current_round?: boolean;
  typing_player_ids?: string[];
  winner: Team | null;
  victory_reason: string;
  is_draw: boolean;
  /** Only present when your_role is "werewolf": only the alpha may submit
   * the night attack. */
  is_alpha_wolf?: boolean;
  /** Current leader, shared only with members of the pack. */
  alpha_wolf_id?: string;
  night_resolving?: boolean;
}

export interface DebugPlayer extends PublicPlayer {
  role: RoleName;
  team: Team;
  is_human: boolean;
}

export interface DebugView {
  mock_decisions?: {
    day: number;
    phase: string;
    action: "vote" | "divine" | "guard" | "attack";
    round: number;
    actor: string;
    target: string;
    reason: string;
    support?: string;
    opposition?: string;
    judgment?: string;
    inference?: string;
  }[];
  session_id: string;
  phase: Phase;
  day: number;
  /** Night zero precedes the first discussion. Null until the first dawn. */
  last_resolved_night?: number | null;
  vote_round: number;
  runoff_candidates: string[];
  players: DebugPlayer[];
  chat_log: ChatMessage[];
  divine_records: DivineResult[];
  medium_records: MediumResult[];
  guard_records: GuardRecord[];
  pack_candidates?: PackTarget[];
  attack_records: (PackTarget & { succeeded: boolean })[];
  vote_records: VoteRecordEntry[];
  death_records: { player_id: string; cause: DeathCause; day: number }[];
  co_declarations: CoDeclarationRecord[];
  freemason_partner_claims?: FreemasonPartnerClaim[];
  speech_events?: SpeechEventRecord[];
  winner: Team | null;
  victory_reason: string;
  is_draw: boolean;
}

export interface CreateGameResponse {
  session_id: string;
  human_player_id: string;
  player_names: Record<string, string>;
}

export const ROLE_LABELS: Record<RoleName, string> = {
  villager: "村人",
  werewolf: "人狼",
  madman: "狂人",
  seer: "占い師",
  medium: "霊媒師",
  hunter: "狩人",
  fox: "妖狐",
  freemason: "共有者",
};

export const ROLE_DEFINITIONS_JA: Record<RoleName, string> = {
  villager: "議論と投票で人狼を追放する",
  werewolf: "夜に仲間と相談し襲撃先を決定する",
  madman: "人狼陣営。特殊能力はないが人狼の勝利を助ける",
  seer: "毎夜1人を占い人狼か判定する",
  medium: "処刑された人が人狼かどうかを自動で知る",
  hunter: "1日目夜から毎夜1人を護衛する（自分は不可・連続護衛は可）",
  fox: "占われると呪殺される。生き残れば勝利する",
  freemason: "相方と確定白として協調する",
};

export const PHASE_LABELS: Record<Phase, string> = {
  waiting: "待機中",
  night: "夜",
  dawn: "夜明け",
  discussion: "議論中",
  voting: "投票中",
  runoff: "決選投票",
  vote_result: "処刑結果",
  game_over: "終了",
};
