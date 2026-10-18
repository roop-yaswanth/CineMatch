// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Passcode gate: the /gate page.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// import type { Metadata } from "next";
// import { Suspense } from "react";
// import GateForm from "./GateForm";
//
// export const metadata: Metadata = {
//   title: "Enter passcode",
//   robots: { index: false, follow: false },
// };
//
// /** Site-wide passcode gate (see src/lib/siteGate.ts and src/proxy.ts). */
// export default function GatePage() {
//   return (
//     <main className="gate-page">
//       <Suspense fallback={null}>
//         <GateForm />
//       </Suspense>
//     </main>
//   );
// }
