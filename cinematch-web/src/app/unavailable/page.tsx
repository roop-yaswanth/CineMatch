import type { Metadata } from "next";
import Link from "next/link";
import LegalShell from "@/components/ui/LegalShell";

export const metadata: Metadata = {
  title: "Not available in your region",
  robots: { index: false, follow: false },
};

export default function UnavailablePage() {
  return (
    <LegalShell title="Not available in your region">
      <p>
        CineMatch isn&rsquo;t offered in your country or region. Local data-protection
        laws there require personal data to be stored inside the country, which
        this service can&rsquo;t do.
      </p>
      <p>
        No account was created and nothing about your visit was stored. You can still
        read our <Link href="/privacy">Privacy Policy</Link> and{" "}
        <Link href="/terms">Terms of Service</Link>.
      </p>
    </LegalShell>
  );
}
