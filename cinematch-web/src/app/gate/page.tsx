import type { Metadata } from "next";
import { Suspense } from "react";
import GateForm from "./GateForm";

export const metadata: Metadata = {
  title: "Enter passcode",
  robots: { index: false, follow: false },
};

/** Site-wide passcode gate (see src/lib/siteGate.ts and src/proxy.ts). */
export default function GatePage() {
  return (
    <main className="gate-page">
      <Suspense fallback={null}>
        <GateForm />
      </Suspense>
    </main>
  );
}
