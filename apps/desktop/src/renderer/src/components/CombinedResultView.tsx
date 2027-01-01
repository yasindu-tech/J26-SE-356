import type { CombinedResult, Contribution, ModuleKey } from "../screening/screeningTypes";
import {
  LEAN_TEXT,
  MODULE_LABELS,
  headline,
  inHundred,
  leanOf,
  logPosition,
  percent,
  rateRows,
  skippedText,
  times,
} from "../screening/screeningView";
import { InfoTip } from "./InfoTip";
import "./CombinedResultView.css";

// The combined screening result (decided 1 Jan 2027, vault: Fusion-Decision-and-Plan-2027-01).
// It shows six things: the decision, the chance with its range, each test's contribution, what
// was missing, each test's own reasons (one click down, on the part's own screen), and the same
// result at clinics where 1, 2 or 5 in 100 have Parkinson's. The top layer is exact: starting
// odds times each strength equal the final odds. Screening wording only, never a diagnosis.

export function CombinedResultView({
  result,
  onOpenPart,
}: {
  result: CombinedResult;
  /** Opens a part's own result (its reasons). Absent for a part that has no screen here. */
  onOpenPart?: (module: ModuleKey) => void;
}) {
  return (
    <div className="cr">
      <DecisionCard result={result} />
      {result.contributions.length > 0 && <ContributionsCard result={result} onOpenPart={onOpenPart} />}
      {result.skipped.length > 0 && <MissingCard result={result} onOpenPart={onOpenPart} />}
      {result.final_chance !== null && <ClinicRatesCard result={result} />}
      <AboutCard result={result} />
    </div>
  );
}

// ------------------------------------------------------------------ decision

function DecisionCard({ result }: { result: CombinedResult }) {
  const h = headline(result);
  return (
    <section className={`card cr__decision cr__decision--${h.tone}`} aria-label="Screening result">
      <p className="eyebrow">Combined screening result · research prototype</p>
      <h2 className="cr__title">{h.title}</h2>
      <p className="cr__detail">{h.detail}</p>
      {result.final_chance !== null && result.range_95 && <ChanceScale result={result} />}
    </section>
  );
}

/** The chance on one scale: the starting chance, the result with its 95% range, and where the
 *  result could land if the missing tests were done (wider, lighter). */
function ChanceScale({ result }: { result: CombinedResult }) {
  const final = result.final_chance ?? 0;
  const [lo, hi] = result.range_95 ?? [final, final];
  const could = result.range_if_missing_done;
  const top = niceTop(Math.max(hi, could?.[1] ?? 0, result.lines?.[1] ?? 0, result.starting_chance) * 1.15);
  const at = (x: number) => `${Math.min(100, (x / top) * 100)}%`;
  const wider = could !== null && (could[0] < lo - 1e-6 || could[1] > hi + 1e-6);
  return (
    <div className="cr__scale">
      <div className="cr__track" role="img" aria-label={`Chance ${percent(final)}, 95% range ${percent(lo)} to ${percent(hi)}`}>
        {wider && could && (
          <div className="cr__could" style={{ left: at(could[0]), width: `calc(${at(could[1])} - ${at(could[0])})` }} />
        )}
        <div className="cr__band" style={{ left: at(lo), width: `calc(${at(hi)} - ${at(lo)})` }} />
        {result.lines?.map((line, i) => (
          <div key={line} className="cr__line" style={{ left: at(line) }} title={i === 0 ? "Low line" : "High line"} />
        ))}
        <div className="cr__start" style={{ left: at(result.starting_chance) }} title="Before testing" />
        <div className="cr__marker" style={{ left: at(final) }} />
      </div>
      <div className="cr__axis mono" aria-hidden="true">
        <span>0%</span>
        <span>{percent(top / 2)}</span>
        <span>{percent(top)}</span>
      </div>
      <ul className="cr__legend">
        <li>
          <span className="cr__key cr__key--marker" />
          Result <strong className="mono">{percent(final)}</strong>
          <span className="cr__chip mono">
            95% range {percent(lo)}–{percent(hi)}
          </span>
        </li>
        <li>
          <span className="cr__key cr__key--start" />
          Before testing <span className="mono">{percent(result.starting_chance)}</span>
        </li>
        {result.lines && (
          <li>
            <span className="cr__key cr__key--line" />
            Referral lines{" "}
            <span className="mono">
              {percent(result.lines[0])} and {percent(result.lines[1])}
            </span>
          </li>
        )}
        {wider && could && (
          <li>
            <span className="cr__key cr__key--could" />
            If the missing tests were done:{" "}
            <span className="mono">
              {percent(could[0])}–{percent(could[1])}
            </span>
            <InfoTip label="About this range">
              A missing test is never counted as normal. This wider range shows where the result could
              land once the missing tests are done, so it widens with every test that is missing.
            </InfoTip>
          </li>
        )}
      </ul>
      {result.range_crosses_a_line && (
        <p className="cr__notice" role="note">
          The missing tests could move this result across a referral line.
        </p>
      )}
    </div>
  );
}

/** A round top for the axis, so the result is never squeezed into one corner. */
function niceTop(x: number): number {
  for (const t of [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1]) if (x <= t) return t;
  return 1;
}

// ------------------------------------------------------------- contributions

function ContributionsCard({
  result,
  onOpenPart,
}: {
  result: CombinedResult;
  onOpenPart?: (module: ModuleKey) => void;
}) {
  return (
    <section className="card" aria-labelledby="cr-contrib">
      <p className="eyebrow">How each test moved the chance</p>
      <h3 className="card__title" id="cr-contrib">
        Each test multiplies the odds by its strength
        <InfoTip label="What a strength is">
          A strength compares how often a score like this one was seen in people with Parkinson's and in
          people without it, among people the model never trained on. ×1 means no information; above ×1
          moves the chance up, below ×1 moves it down. Multiplying the starting odds by every strength
          gives the result exactly.
        </InfoTip>
      </h3>
      <ol className="cr__rows">
        <li className="cr__row cr__row--scale" aria-hidden="true">
          <span />
          <div className="cr__lr-scale note">
            <span>×¼ less likely</span>
            <span>×1 no change</span>
            <span>more likely ×4</span>
          </div>
          <span />
        </li>
        <li className="cr__row cr__row--end">
          <span className="cr__row-name">Before testing</span>
          <span className="note">The clinic&rsquo;s rate, set in Settings</span>
          <span className="cr__row-value mono">{percent(result.starting_chance)}</span>
        </li>
        {result.contributions.map((c) => (
          <ContributionRow key={c.module} c={c} onOpen={onOpenPart ? () => onOpenPart(c.module) : undefined} />
        ))}
        {result.final_chance !== null && (
          <li className="cr__row cr__row--end">
            <span className="cr__row-name">After these tests</span>
            <span className="note">Starting odds × every strength</span>
            <span className="cr__row-value mono">{percent(result.final_chance)}</span>
          </li>
        )}
      </ol>
    </section>
  );
}

function ContributionRow({ c, onOpen }: { c: Contribution; onOpen?: () => void }) {
  const lean = leanOf(c);
  const pos = logPosition(c.strength);
  const lo = logPosition(c.strength_low);
  const hi = logPosition(c.strength_high);
  const label = `${MODULE_LABELS[c.module]}${c.sub_model ? ` (${subModelLabel(c.sub_model)})` : ""}`;
  return (
    <li className={`cr__row cr__row--${lean}`}>
      <span className="cr__row-name">{label}</span>
      <div className="cr__lr" role="img" aria-label={`${times(c.strength)}, ${LEAN_TEXT[lean]}`}>
        <div className="cr__lr-mid" />
        <div className="cr__lr-range" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
        <div
          className="cr__lr-bar"
          style={pos >= 0.5 ? { left: "50%", width: `${(pos - 0.5) * 100}%` } : { left: `${pos * 100}%`, width: `${(0.5 - pos) * 100}%` }}
        />
        <div className="cr__lr-dot" style={{ left: `${pos * 100}%` }} />
      </div>
      <span className="cr__row-value mono">{times(c.strength)}</span>
      <span className="cr__row-sub note">
        {LEAN_TEXT[lean]} · range {times(c.strength_low)}–{times(c.strength_high)}
      </span>
      {onOpen && (
        <button type="button" className="cr__link" onClick={onOpen}>
          Its reasons →
        </button>
      )}
    </li>
  );
}

function subModelLabel(sub: string): string {
  return { paired: "T1 + DTI", t1: "T1 only", dti: "DTI only", ge2: "primary model", ge1: "secondary model" }[sub] ?? sub;
}

// ------------------------------------------------------------------- missing

function MissingCard({
  result,
  onOpenPart,
}: {
  result: CombinedResult;
  onOpenPart?: (module: ModuleKey) => void;
}) {
  return (
    <section className="card" aria-labelledby="cr-missing">
      <p className="eyebrow">Not counted</p>
      <h3 className="card__title" id="cr-missing">
        What was missing
      </h3>
      <p className="note">A missing test makes the answer less sure. It is never counted as normal.</p>
      <ul className="cr__missing">
        {result.skipped.map((s) => (
          <li key={s.module} className="cr__miss">
            <span className="cr__miss-name">{MODULE_LABELS[s.module]}</span>
            <span className="cr__miss-why">{skippedText(s.module, s.reason)}</span>
            {onOpenPart && s.reason !== "not captured" && (
              <button type="button" className="cr__link" onClick={() => onOpenPart(s.module)}>
                Its own result →
              </button>
            )}
          </li>
        ))}
      </ul>
      {result.suggest_next.length > 0 && (
        <p className="cr__notice" role="note">
          Adding {result.suggest_next.map((m) => inSentence(m)).join(" or ")} now could settle this result.
        </p>
      )}
    </section>
  );
}

function inSentence(module: string): string {
  const label = MODULE_LABELS[module as ModuleKey] ?? module;
  return module === "mri" ? "an MRI" : `a ${label.toLowerCase()} test`;
}

// ----------------------------------------------------------------- clinic rates

function ClinicRatesCard({ result }: { result: CombinedResult }) {
  const rows = rateRows(result);
  if (rows.length === 0) return null;
  return (
    <section className="card" aria-labelledby="cr-rates">
      <p className="eyebrow">Depends on the clinic</p>
      <h3 className="card__title" id="cr-rates">
        The same results at other clinics
        <InfoTip label="Why the clinic matters">
          The same test results mean more where Parkinson&rsquo;s is more common. This shows how often a
          result like this one would be right at clinics where 1, 2 or 5 in 100 people screened have
          Parkinson&rsquo;s.
        </InfoTip>
      </h3>
      <div className="cr__rates">
        {rows.map((row) => (
          <div key={row.rate} className={`cr__rate${row.current ? " cr__rate--on" : ""}`}>
            <span className="note">Clinic rate {row.rate} in 100{row.current ? " (yours)" : ""}</span>
            <span className="cr__rate-value mono">{percent(row.chance)}</span>
            <span className="note">{inHundred(row.chance)} with these results</span>
          </div>
        ))}
      </div>
    </section>
  );
}

// -------------------------------------------------------------------- about

function AboutCard({ result }: { result: CombinedResult }) {
  return (
    <details className="card cr__about">
      <summary className="cr__about-head">About this result</summary>
      <ul className="cr__about-list">
        {result.notes.map((n) => (
          <li key={n}>{n}</li>
        ))}
        <li>
          Tests are combined by multiplying their evidence (likelihood ratios, as in the MDS prodromal
          criteria). This assumes the tests do not repeat each other&rsquo;s evidence; that is still being
          checked on people who did several tests.
        </li>
        <li>
          Referral lines: {result.lines ? `${percent(result.lines[0])} and ${percent(result.lines[1])}` : "not set yet"}.
        </li>
        {result.tables.map((t) => (
          <li key={`${t.module}-${t.sub_model}`} className="mono">
            {MODULE_LABELS[t.module]} table: {t.model_version}
          </li>
        ))}
        <li className="mono">Rule: {result.rule_version}</li>
      </ul>
      <p className="note">
        A screening and triage aid for a clinician, not a diagnosis. A low result is not a clearance.
      </p>
    </details>
  );
}
