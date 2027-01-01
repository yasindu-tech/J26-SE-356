import type { CombinedResult, Contribution, Decision, ModuleKey } from "./screeningTypes";

// Pure formatting for the combined screening result, so the screen's wording and numbers are
// tested without rendering. Screening language only: "refer", "retest", "no referral needed";
// never a diagnosis, never "cleared" or "negative".

export const MODULE_LABELS: Record<ModuleKey, string> = {
  mri: "MRI",
  voice: "Voice",
  tapping: "Finger tapping",
  gait: "Walking",
};

/** The clinic rates the screen shows side by side (CLAUDE.md 3.4: 1, 2 and 5 in 100). */
export const CLINIC_RATES = [1, 2, 5] as const;
export type ClinicRate = (typeof CLINIC_RATES)[number];

export type Tone = Decision | "unset" | "none";

export interface Headline {
  tone: Tone;
  title: string;
  detail: string;
}

/** A chance as a percentage a clinician can read: "4.6%", "0.9%", "38%". */
export function percent(chance: number): string {
  const pct = chance * 100;
  if (pct < 0.1) return "under 0.1%";
  if (pct > 99.9) return "over 99.9%";
  if (pct < 10) return `${pct.toFixed(1)}%`;
  return `${Math.round(pct)}%`;
}

/** "about 5 in 100" for the same chance, which is easier to picture than a percentage. */
export function inHundred(chance: number): string {
  const n = chance * 100;
  if (n < 1) return "fewer than 1 in 100";
  return `about ${n < 10 ? Math.round(n * 10) / 10 : Math.round(n)} in 100`;
}

export function headline(r: CombinedResult): Headline {
  if (r.final_chance === null) {
    return {
      tone: "none",
      title: "No combined result",
      detail: "None of the tests could be combined yet. A missing test is never counted as normal.",
    };
  }
  const chance = `Chance of Parkinson's after these tests: ${percent(r.final_chance)}, up from ${percent(r.starting_chance)} before testing.`;
  switch (r.decision) {
    case "refer":
      return { tone: "refer", title: "Refer to a specialist", detail: `${chance} This is a prioritised referral, not a diagnosis.` };
    case "retest":
      return { tone: "retest", title: "Retest in 2 to 3 months", detail: `${chance} Or add a missing test now, if that would settle it.` };
    case "no_referral":
      return { tone: "no_referral", title: "No referral needed", detail: `${chance} Not prioritised; this is not a clearance.` };
    default:
      return {
        tone: "unset",
        title: percent(r.final_chance),
        detail: "Chance of Parkinson's after these tests. The referral lines are not set yet (they are being agreed with the supervisors and a neurologist), so no decision is shown.",
      };
  }
}

/** Strength as "×2.38" (two decimals below 10). */
export function times(strength: number): string {
  return `×${strength < 10 ? strength.toFixed(2) : Math.round(strength)}`;
}

export type Lean = "up" | "down" | "flat";

export function leanOf(c: Contribution): Lean {
  if (c.strength_low > 1) return "up";
  if (c.strength_high < 1) return "down";
  return "flat";
}

export const LEAN_TEXT: Record<Lean, string> = {
  up: "towards Parkinson's",
  down: "away from Parkinson's",
  flat: "no clear information either way",
};

/** Position on a log scale from ×1/4 (0) through ×1 (0.5) to ×4 (1), clamped. */
export function logPosition(strength: number, span = 4): number {
  const x = Math.log(strength) / Math.log(span); // -1 .. 1
  return Math.min(1, Math.max(0, 0.5 + x / 2));
}

/** Why a test did not count, in words for the clinician. */
export function skippedText(module: ModuleKey, reason: string): string {
  if (reason === "not captured") return "Not added to this assessment.";
  if (reason.startsWith("no strength table yet")) {
    return "Shown beside, not counted: walking has no strength table yet.";
  }
  if (reason.startsWith("no strength table")) {
    return `Not counted: the ${MODULE_LABELS[module].toLowerCase()} model has no strength table yet, so its evidence cannot be weighed.`;
  }
  return `Not counted: ${reason}`;
}

export interface RateRow {
  rate: ClinicRate;
  chance: number;
  current: boolean;
}

/** The same results at clinics where 1, 2 or 5 in 100 have Parkinson's. */
export function rateRows(r: CombinedResult): RateRow[] {
  if (!r.chance_at_prevalence) return [];
  return CLINIC_RATES.flatMap((rate) => {
    const chance = r.chance_at_prevalence?.[String(rate / 100)];
    return chance === undefined ? [] : [{ rate, chance, current: Math.abs(rate / 100 - r.starting_chance) < 1e-9 }];
  });
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

const isChance = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1;
const isPair = (v: unknown): v is [number, number] =>
  Array.isArray(v) && v.length === 2 && isChance(v[0]) && isChance(v[1]) && v[0] <= v[1];

/** The backend's reply, checked before anything is shown (as the voice reply is). */
export function parseCombined(raw: unknown): CombinedResult | null {
  if (!isRecord(raw)) return null;
  const r = raw as Partial<CombinedResult> & Record<string, unknown>;
  if (!isChance(r.starting_chance) || !(r.final_chance === null || isChance(r.final_chance))) return null;
  if (!(r.range_95 === null || isPair(r.range_95))) return null;
  if (!Array.isArray(r.contributions) || !Array.isArray(r.skipped)) return null;
  for (const c of r.contributions) {
    if (!isRecord(c) || typeof c.strength !== "number" || !(c.strength > 0)) return null;
  }
  if (r.decision !== null && r.decision !== "refer" && r.decision !== "retest" && r.decision !== "no_referral") {
    return null;
  }
  return {
    rule_version: String(r.rule_version ?? ""),
    starting_chance: r.starting_chance,
    final_chance: r.final_chance ?? null,
    range_95: r.range_95 ?? null,
    range_if_missing_done: isPair(r.range_if_missing_done) ? r.range_if_missing_done : null,
    decision: r.decision ?? null,
    decision_text: String(r.decision_text ?? ""),
    contributions: r.contributions as Contribution[],
    skipped: r.skipped as CombinedResult["skipped"],
    range_crosses_a_line: Boolean(r.range_crosses_a_line),
    suggest_next: Array.isArray(r.suggest_next) ? r.suggest_next.map(String) : [],
    notes: Array.isArray(r.notes) ? r.notes.map(String) : [],
    chance_at_prevalence: isRecord(r.chance_at_prevalence) ? (r.chance_at_prevalence as Record<string, number>) : null,
    lines: isPair(r.lines) ? r.lines : null,
    tables: Array.isArray(r.tables) ? (r.tables as CombinedResult["tables"]) : [],
    ignored_tables: Array.isArray(r.ignored_tables) ? (r.ignored_tables as CombinedResult["ignored_tables"]) : [],
  };
}
