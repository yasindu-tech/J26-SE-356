import type { GaitResult } from "../gait/gaitTypes";
import type { MriResult } from "../mri/mriTypes";
import type { TappingOutcome } from "../tapping/tappingTypes";
import type { VoiceOutcome } from "../voice/voiceHistory";
import type { ModuleScore } from "./screeningTypes";

// Each module's own result, turned into the one shape the combining rule reads: a 0-1 score
// (higher = more Parkinson's-like) or "not usable" with the reason. The recipes are the ones in
// docs/fusion/score-and-strength-table-contract.md, Part A. A part that was not added sends
// nothing: it is skipped by the rule, never counted as normal.

export type GaitOutcome =
  | { kind: "record"; id: string; result: GaitResult }
  | { kind: "failed"; message: string };

function notUsable(module: ModuleScore["module"], reason: string): ModuleScore {
  return { module, usable: false, score: null, reason, model_version: null, sub_model: null };
}

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export function mriInput(result: MriResult): ModuleScore {
  if (result.status !== "scored" || !result.score) {
    return notUsable("mri", result.abstain_reason ?? result.error ?? "the MRI part did not give a score");
  }
  if (!result.fusion_model_version) {
    // A result from a model made before strength tables existed has no table to be read with.
    return notUsable("mri", "made by an older MRI model that has no strength table; run the scan again");
  }
  return {
    module: "mri",
    usable: true,
    score: sigmoid(result.score.value), // contract Part A: MRI log-odds -> 0-1
    reason: null,
    model_version: result.fusion_model_version,
    sub_model: result.model_set,
  };
}

export function voiceInput(outcome: VoiceOutcome): ModuleScore {
  if (outcome.kind === "failed") return notUsable("voice", outcome.message);
  const r = outcome.result;
  if (r.kind !== "scored") {
    return notUsable("voice", r.problems[0] ?? "the recording did not pass the quality check");
  }
  return {
    module: "voice",
    usable: true,
    score: r.riskScore,
    reason: null,
    model_version: r.pipelineVersion,
    sub_model: null,
  };
}

export function tappingInput(outcome: TappingOutcome): ModuleScore {
  if (outcome.kind === "failed") return notUsable("tapping", outcome.message);
  const r = outcome.result;
  return {
    module: "tapping",
    usable: true,
    score: r.score.value,
    reason: null,
    model_version: `tapping-${r.model.demo_model_sha8}`,
    sub_model: r.target,
  };
}

export function gaitInput(outcome: GaitOutcome): ModuleScore {
  if (outcome.kind === "failed") return notUsable("gait", outcome.message);
  const r = outcome.result;
  const p = r.probabilities;
  if (!r.available || !p || p.length < 2) {
    return notUsable("gait", r.reasons[0] ?? "the video could not be scored");
  }
  // Contract Part A, walking: one number that rises with severity = 1 - p(level 0).
  const score = Math.min(1, Math.max(0, 1 - p[0]));
  return {
    module: "gait",
    usable: true,
    score,
    reason: null,
    model_version: r.model_version,
    sub_model: null,
  };
}

export interface FinishedParts {
  mri: MriResult | null;
  voice: VoiceOutcome | null;
  tapping: TappingOutcome | null;
  gait: GaitOutcome | null;
}

/** The parts that were added and have ended, in the rule's order. Parts not added send nothing. */
export function screeningInputs(parts: FinishedParts): ModuleScore[] {
  const out: ModuleScore[] = [];
  if (parts.mri) out.push(mriInput(parts.mri));
  if (parts.voice) out.push(voiceInput(parts.voice));
  if (parts.tapping) out.push(tappingInput(parts.tapping));
  if (parts.gait) out.push(gaitInput(parts.gait));
  return out;
}
