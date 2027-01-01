// The combined screening result (POST /api/v1/screening/combine,
// services/backend/app/schemas/screening.py, models/fusion/src/evidence_rule.py).
// Screening and triage only: the three results are referral decisions, never a diagnosis.

export type ModuleKey = "mri" | "voice" | "tapping" | "gait";

/** One module's result for this patient (docs/fusion/score-and-strength-table-contract.md, Part A). */
export interface ModuleScore {
  module: ModuleKey;
  usable: boolean;
  /** 0 to 1, higher = more Parkinson's-like. Null when not usable. */
  score: number | null;
  /** Plain words, when not usable. */
  reason: string | null;
  /** Must match the model_version of the module's strength table. */
  model_version: string | null;
  sub_model: string | null;
}

export interface CombineRequest {
  tests: ModuleScore[];
  /** How common Parkinson's is among the people this clinic screens, e.g. 0.02. */
  starting_chance: number;
}

export type Decision = "no_referral" | "retest" | "refer";

export interface Contribution {
  module: ModuleKey;
  sub_model: string | null;
  score: number;
  band: string;
  strength: number;
  strength_low: number;
  strength_high: number;
  direction: string;
}

export interface SkippedTest {
  module: ModuleKey;
  reason: string;
}

export interface CombinedResult {
  rule_version: string;
  starting_chance: number;
  final_chance: number | null;
  range_95: [number, number] | null;
  range_if_missing_done: [number, number] | null;
  decision: Decision | null;
  decision_text: string;
  contributions: Contribution[];
  skipped: SkippedTest[];
  range_crosses_a_line: boolean;
  suggest_next: string[];
  notes: string[];
  /** The final chance for the same results at clinics where 1, 2 or 5 in 100 have Parkinson's. */
  chance_at_prevalence: Record<string, number> | null;
  /** [low, high], or null while the team has not agreed them. */
  lines: [number, number] | null;
  tables: { module: ModuleKey; sub_model: string | null; model_version: string }[];
  ignored_tables: { file: string; reason: string }[];
}
