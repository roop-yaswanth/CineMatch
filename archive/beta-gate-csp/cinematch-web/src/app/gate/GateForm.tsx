// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Passcode gate: the passcode form.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// "use client";
//
// import { useId, useState } from "react";
// import { useSearchParams } from "next/navigation";
// import { IconCineMatch } from "@/components/shared/icons";
// import { safeNextPath } from "@/lib/siteGate";
//
// export default function GateForm() {
//   const params = useSearchParams();
//   const inputId = useId();
//   const errorId = useId();
//   const [value, setValue] = useState("");
//   const [busy, setBusy] = useState(false);
//   const [error, setError] = useState("");
//
//   const submit = async (e: React.FormEvent) => {
//     e.preventDefault();
//     if (!value.trim() || busy) return;
//     setBusy(true);
//     setError("");
//     try {
//       const res = await fetch("/api/gate", {
//         method: "POST",
//         headers: { "content-type": "application/json" },
//         body: JSON.stringify({ passcode: value }),
//       });
//       if (res.ok) {
//         // Full navigation, so the proxy sees the new pass cookie.
//         window.location.replace(safeNextPath(params.get("next")));
//         return;
//       }
//       if (res.status === 429) {
//         const d = (await res.json().catch(() => ({}))) as { retryAfter?: number };
//         setError(`Too many attempts. Try again in ${Math.max(1, Math.ceil((d.retryAfter ?? 60) / 60))} min.`);
//       } else {
//         setError("That passcode isn't right.");
//       }
//       setValue("");
//     } catch {
//       setError("Couldn't check the passcode. Please try again.");
//     }
//     setBusy(false);
//   };
//
//   return (
//     <form className="gate-card" onSubmit={submit} noValidate>
//       <div className="gate-brand">
//         <IconCineMatch size={44} />
//         <span>CineMatch</span>
//       </div>
//       <label htmlFor={inputId} className="gate-title">Enter passcode</label>
//       <input
//         id={inputId}
//         className="gate-input"
//         type="password"
//         autoComplete="current-password"
//         autoFocus
//         value={value}
//         onChange={(e) => {
//           setValue(e.target.value);
//           if (error) setError("");
//         }}
//         aria-invalid={error ? true : undefined}
//         aria-describedby={error ? errorId : undefined}
//         placeholder="Passcode"
//         maxLength={200}
//       />
//       {error && (
//         <p id={errorId} className="gate-error" role="alert">{error}</p>
//       )}
//       <button type="submit" className="btn btn-primary gate-submit" disabled={busy || !value.trim()}>
//         {busy ? "Checking…" : "Continue"}
//       </button>
//     </form>
//   );
// }
