/**
 * AuthRepository — abstraction for authentication.
 * Domain (login, session refresh, logout) depends on this interface.
 * Whether the backend is Firebase, Auth0, or custom SQL is hidden.
 */

import type { UserSession } from "../types/movie";

export interface AuthRepository {
  loginWithGoogle(credential: string, ageConfirmed?: boolean): Promise<UserSession>;
  refreshSession(authToken: string): Promise<UserSession>;
  refreshSessionFromCookie(): Promise<UserSession>;
  logout(sessionId: string): Promise<void>;
}
