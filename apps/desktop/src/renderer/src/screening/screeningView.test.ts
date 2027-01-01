import { describe, expect, it } from "vitest";
import type { CombinedResult } from "./screeningTypes";
import { headline, inHundred, leanOf, logPosition, parseCombined, percent, rateRows, skippedText, times } from "./screeningView";

function result(overrides: Partial<CombinedResult> = {}): CombinedResult {
  return {
    rule_version: "evidence-rule-1",
    starting_chance: 0.02,
    final_chance: 0.0463,
    range_95: [0.0306, 0.0697],
    range_if_missing_done: [0.012, 0.21],
    decision: null,
    decision_text: "Referral lines not set yet",
    contributions: [
      {
        module: "mri",
        sub_model: "paired",
        score: 0.9,
        band: "0.812-1",
        strength: 2.38,
        strength_low: 1.54,
        strength_high: 3.68,
        direction: "towards Parkinson's",
      },
    ],
    skipped: [{ module: "voice", reason: "no strength table for this model" }],
    range_crosses_a_line: false,
    suggest_next: [],
    notes: [],
    chance_at_prevalence: { "0.01": 0.0235, "0.02": 0.0463, "0.05": 0.1113 },
    lines: null,
    tables: [],
    ignored_tables: [],
    ...overrides,
  };
}

describe("numbers a clinician reads", () => {
  it("formats chances and strengths", () => {
    expect(percent(0.0463)).toBe("4.6%");
    expect(percent(0.38)).toBe("38%");
    expect(percent(0.0004)).toBe("under 0.1%");
    expect(inHundred(0.0463)).toBe("about 4.6 in 100");
    expect(inHundred(0.004)).toBe("fewer than 1 in 100");
    expect(times(2.38)).toBe("×2.38");
    expect(times(0.45)).toBe("×0.45");
  });

  it("places strengths on a log scale with ×1 in the middle", () => {
    expect(logPosition(1)).toBeCloseTo(0.5);
    expect(logPosition(4)).toBeCloseTo(1);
    expect(logPosition(0.25)).toBeCloseTo(0);
    expect(logPosition(100)).toBe(1);
    expect(logPosition(2)).toBeCloseTo(1 - logPosition(0.5));
  });

  it("calls a strength a lean only when its whole range is on one side of ×1", () => {
    const c = result().contributions[0]!;
    expect(leanOf(c)).toBe("up");
    expect(leanOf({ ...c, strength: 1.08, strength_low: 0.89, strength_high: 1.32 })).toBe("flat");
    expect(leanOf({ ...c, strength: 0.45, strength_low: 0.33, strength_high: 0.61 })).toBe("down");
  });
});

describe("headline", () => {
  it("gives no decision while the referral lines are not set", () => {
    const h = headline(result());
    expect(h.tone).toBe("unset");
    expect(h.title).toBe("4.6%");
    expect(h.detail).toMatch(/not set yet/);
  });

  it("uses referral wording only, never a diagnosis or a clearance", () => {
    const texts = (["refer", "retest", "no_referral"] as const).map((d) => {
      const h = headline(result({ decision: d, lines: [0.01, 0.05] }));
      return `${h.title} ${h.detail}`.toLowerCase();
    });
    expect(texts[0]).toMatch(/refer to a specialist/);
    expect(texts[0]).toMatch(/not a diagnosis/);
    expect(texts[2]).toMatch(/not a clearance/);
    for (const t of texts) {
      for (const banned of ["positive", "negative", "cleared", "discharged", "you have", "healthy"]) {
        expect(t).not.toContain(banned);
      }
      expect(t.replace("not a diagnosis", "")).not.toContain("diagnos");
    }
  });

  it("says so when nothing could be combined", () => {
    const h = headline(result({ final_chance: null, range_95: null, contributions: [] }));
    expect(h.tone).toBe("none");
    expect(h.detail).toMatch(/never counted as normal/);
  });
});

describe("missing tests and clinic rates", () => {
  it("explains why a test did not count", () => {
    expect(skippedText("voice", "not captured")).toBe("Not added to this assessment.");
    expect(skippedText("voice", "no strength table for this model")).toMatch(/voice model has no strength table/);
    expect(skippedText("gait", "no strength table yet; walking is shown beside")).toMatch(/Shown beside/);
    expect(skippedText("mri", "recording too short")).toBe("Not counted: recording too short");
  });

  it("lists 1, 2 and 5 in 100 and marks the clinic's own rate", () => {
    const rows = rateRows(result());
    expect(rows.map((r) => r.rate)).toEqual([1, 2, 5]);
    expect(rows.find((r) => r.current)?.rate).toBe(2);
    expect(rateRows(result({ chance_at_prevalence: null }))).toEqual([]);
  });
});

describe("parseCombined", () => {
  it("accepts the backend's reply", () => {
    expect(parseCombined(result())).toEqual(result());
  });

  it("refuses a reply it cannot trust", () => {
    expect(parseCombined(null)).toBeNull();
    expect(parseCombined({ ...result(), final_chance: 1.4 })).toBeNull();
    expect(parseCombined({ ...result(), decision: "positive" })).toBeNull();
    expect(parseCombined({ ...result(), range_95: [0.2, 0.1] })).toBeNull();
    expect(parseCombined({ ...result(), contributions: [{ strength: 0 }] })).toBeNull();
  });
});
