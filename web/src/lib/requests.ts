import type { AgentRequest } from "@/lib/types";

/** Whether the agent's request only decides a proposal: its suggestion, which
 * it may file at Drive too. Approve decides the proposal as it suggests. */
export function suggests(request: AgentRequest | null | undefined): boolean {
  return request?.actions.length === 1 && request.actions[0].tool === "proposal_decide";
}
