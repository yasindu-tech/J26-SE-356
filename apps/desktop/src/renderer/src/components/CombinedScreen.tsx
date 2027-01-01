import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import { combineResults } from "../api/screening.api";
import { screeningInputs, type FinishedParts } from "../screening/screeningInputs";
import type { CombinedResult, ModuleKey } from "../screening/screeningTypes";
import { parseCombined, type ClinicRate } from "../screening/screeningView";
import { CombinedResultView } from "./CombinedResultView";

type State =
  | { kind: "loading" }
  | { kind: "ready"; result: CombinedResult }
  | { kind: "error"; message: string };

/** Sends the finished parts' scores to the backend's combining step and shows the result.
 *  Nothing is stored: opening this screen again works the result out again. */
export function CombinedScreen({
  parts,
  clinicRate,
  onOpenPart,
}: {
  parts: FinishedParts;
  clinicRate: ClinicRate;
  onOpenPart: (module: ModuleKey) => void;
}) {
  const [state, setState] = useState<State>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let live = true;
    setState({ kind: "loading" });
    combineResults({ tests: screeningInputs(parts), starting_chance: clinicRate / 100 })
      .then((raw) => {
        if (!live) return;
        const result = parseCombined(raw);
        setState(
          result
            ? { kind: "ready", result }
            : { kind: "error", message: "The backend sent a combined result this app cannot read." },
        );
      })
      .catch((e: unknown) => {
        if (!live) return;
        const message =
          e instanceof ApiError
            ? e.message
            : "Could not reach the backend to combine the results. Check the connection and try again.";
        setState({ kind: "error", message });
      });
    return () => {
      live = false;
    };
  }, [parts, clinicRate, attempt]);

  if (state.kind === "loading") {
    return (
      <section className="card cr__loading" aria-live="polite">
        <span className="cr__spinner" aria-hidden="true" />
        <div>
          <h2 className="card__title">Combining the results</h2>
          <p className="note">Each test&rsquo;s score is weighed with its strength table. This takes a moment.</p>
        </div>
      </section>
    );
  }
  if (state.kind === "error") {
    return (
      <section className="card" aria-label="Combined result not available">
        <p className="eyebrow">Combined screening result</p>
        <h2 className="card__title">The results could not be combined</h2>
        <p className="mri__error" role="alert">
          {state.message}
        </p>
        <p className="note">Each part&rsquo;s own result is still available from the parts screen.</p>
        <div>
          <button type="button" className="btn btn--outline" onClick={() => setAttempt((a) => a + 1)}>
            Try again
          </button>
        </div>
      </section>
    );
  }
  return <CombinedResultView result={state.result} onOpenPart={onOpenPart} />;
}
