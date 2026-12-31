
import type { UserSession } from "../types/movie";

export function getRegion(session: UserSession | null | undefined): string | undefined {
  return session?.profile?.region;
}
