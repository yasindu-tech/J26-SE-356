import { describe, expect, it } from "vitest";
import { failedFixture, scoredFixture } from "../../../shared/tappingResult.fixture";
import { MOCK_GAIT_NOT_SCORED, MOCK_GAIT_SCORED_MIXED } from "../gait/mockGaitResult";
import type { MriResult, MriScore } from "../mri/mriTypes";
import type { VoiceResult } from "../voice/voiceResult";
import { gaitInput, mriInput, screeningInputs, tappingInput, voiceInput } from "./screeningInputs";

function logOdds(value: number): MriScore {
  return {
    kind: "log_odds",
    value,
    interval_95: [value - 1, value + 1],
    interval_method: "spread over fold copies",
    calibrated: false,
    n_training: 0,
    meaning: "Raw score.",
  };
}

function mri(overrides: Partial<MriResult> = {}): MriResult {
  return {
    modality: "mri",
    schema_version: "mri-result/1",
    status: "scored",
    abstain_reason: null,
    error: null,
    model_version: "20270105_120000_abc1234",
    model_set: "paired",
    feature_set: "fs3",
    fusion_model_version: "mri-fs3-paired-20261230_002742",
    availability: { t1: true, dti: true },
    inputs: {},
    validation: { usable: true, problems: [] },
    feature_vector: null,
    score: logOdds(0),
    explanation: null,
    model_card: null,
    disclaimer: "",
    ...overrides,
  };
}

const voiceScored = {
  kind: "scored",
  person: "upload-test",
  referenceLabel: "-",
  sexFairnessNote: "",
  pipelineVersion: "voice-audio-0.1.0",
  nTraining: 61,
  note: "",
  riskScore: 0.7,
  ciLower: 0.5,
  ciUpper: 0.8,
  triagePriority: "prioritised_referral",
  shapTop5: [],
} satisfies VoiceResult;

describe("mriInput", () => {
  it("turns log-odds into a 0-1 score and carries the strength-table key", () => {
    const m = mriInput(mri({ score: logOdds(0) }));
    expect(m).toMatchObject({ module: "mri", usable: true, sub_model: "paired" });
    expect(m.score).toBeCloseTo(0.5);
    expect(m.model_version).toBe("mri-fs3-paired-20261230_002742");
    expect(mriInput(mri({ score: logOdds(2) })).score).toBeGreaterThan(0.85);
  });

  it("an abstained scan is not usable, with its reason, never a score of 0", () => {
    const m = mriInput(mri({ status: "abstained", score: null, abstain_reason: "no usable T1 or DTI series" }));
    expect(m).toEqual({
      module: "mri",
      usable: false,
      score: null,
      reason: "no usable T1 or DTI series",
      model_version: null,
      sub_model: null,
    });
  });

  it("a result from an older model without a strength-table key is not counted", () => {
    const m = mriInput(mri({ fusion_model_version: null }));
    expect(m.usable).toBe(false);
    expect(m.reason).toMatch(/older MRI model/);
  });
});

describe("voiceInput, tappingInput and gaitInput", () => {
  it("voice uses risk_score as it is; a failed or abstained recording is not usable", () => {
    expect(voiceInput({ kind: "result", result: voiceScored })).toMatchObject({ usable: true, score: 0.7 });
    expect(voiceInput({ kind: "failed", message: "backend down" })).toMatchObject({ usable: false, reason: "backend down" });
    const abstained: VoiceResult = { ...voiceScored, kind: "abstained", problems: ["too short"] };
    expect(voiceInput({ kind: "result", result: abstained })).toMatchObject({ usable: false, reason: "too short" });
  });

  it("tapping uses its score and names the model by target", () => {
    const t = tappingInput({ kind: "scored", result: scoredFixture() });
    expect(t.usable).toBe(true);
    expect(t.sub_model).toBe(scoredFixture().target);
    expect(t.score).toBe(scoredFixture().score.value);
    expect(tappingInput({ kind: "failed", message: failedFixture().reason, ref: null }).usable).toBe(false);
  });

  it("walking: 1 - p(level 0), a number that rises with severity; an unscored video is not usable", () => {
    const g = gaitInput({ kind: "record", id: "g1", result: MOCK_GAIT_SCORED_MIXED });
    const p0 = MOCK_GAIT_SCORED_MIXED.probabilities?.[0] ?? NaN;
    expect(g.score).toBeCloseTo(1 - p0);
    expect(gaitInput({ kind: "record", id: "g2", result: MOCK_GAIT_NOT_SCORED }).usable).toBe(false);
  });
});

describe("screeningInputs", () => {
  it("sends only the parts that were added, never a stand-in for a missing one", () => {
    const tests = screeningInputs({ mri: mri(), voice: null, tapping: null, gait: null });
    expect(tests.map((t) => t.module)).toEqual(["mri"]);
    expect(screeningInputs({ mri: null, voice: null, tapping: null, gait: null })).toEqual([]);
  });
});
