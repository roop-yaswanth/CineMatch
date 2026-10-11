import { httpRequest } from "@/infrastructure/http/HttpClient";
import type { AuthRepository } from "@/domain/repositories/AuthRepository";
import type { UserSession } from "@/domain/types/movie";

export class HttpAuthRepository implements AuthRepository {
  loginWithGoogle(credential: string, ageConfirmed = false): Promise<UserSession> {
    // P1: auth touches Mongo + Google verify — can exceed the 6s default on a
    // cold backend, flipping a slow login into a false "server sleeping".
    return httpRequest<UserSession>("/api/auth/google", {
      method: "POST",
      body: JSON.stringify({ credential, age_confirmed: ageConfirmed }),
      timeout: 30000,
    });
  }
  refreshSession(authToken: string): Promise<UserSession> {
    return httpRequest<UserSession>("/api/auth/refresh", {
      method: "POST",
      body: JSON.stringify({ auth_token: authToken }),
      timeout: 30000,
    });
  }
  refreshSessionFromCookie(): Promise<UserSession> {
    // httpOnly-cookie refresh — no secret in JS. Same-origin fetch sends
    // cookies automatically; the proxy forwards them as `x-auth-token`.
    return httpRequest<UserSession>("/api/auth/refresh", {
      method: "POST",
      body: JSON.stringify({}),
      timeout: 30000,
    });
  }
  logout(sessionId: string): Promise<void> {
    return httpRequest<void>("/api/logout", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    });
  }
}

export const authRepository = new HttpAuthRepository();
