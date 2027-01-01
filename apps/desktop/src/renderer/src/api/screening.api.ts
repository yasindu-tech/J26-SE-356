import { apiFetch } from "./client";
import type { CombineRequest } from "../screening/screeningTypes";

/** Combines one patient's test results into one screening result. Nothing is stored. The reply
 *  is untrusted: callers pass it through parseCombined before showing anything. */
export function combineResults(request: CombineRequest): Promise<unknown> {
  return apiFetch<unknown>("/api/v1/screening/combine", {
    method: "POST",
    body: JSON.stringify(request),
  });
}
