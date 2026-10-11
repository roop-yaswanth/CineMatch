import type { Metadata } from "next";
import Link from "next/link";
import LegalShell from "@/components/ui/LegalShell";

export const metadata: Metadata = {
  title: "Terms of Service",
  description: "The terms governing your use of CineMatch.",
  alternates: { canonical: "/terms" },
};

// Keep in sync with TERMS_VERSION in cinematchproapi/mongo_store.py.
const UPDATED = "2026-10-11";
const CONTACT = "class2t24@gmail.com";

export default function TermsPage() {
  return (
    <LegalShell title="Terms of Service" updated={UPDATED}>
      <p>
        Welcome to CineMatch. By creating an account or using the service, you agree to
        these Terms and acknowledge our <Link href="/privacy">Privacy Policy</Link>. If you
        don&rsquo;t agree, please don&rsquo;t use the service.
      </p>

      <h2>1. The service</h2>
      <p>
        CineMatch is a free, non-commercial movie-recommendation service run as a student
        project. It suggests films using the preferences you set and the titles you rate.
        It does not stream or sell movies.
      </p>

      <h2>2. Who can use it</h2>
      <ul>
        <li>
          You must be <strong>18 or older</strong>. The catalogue includes films for mature
          audiences, and we don&rsquo;t collect data from minors. We ask your age before
          sign-in and may close accounts we believe belong to someone younger.
        </li>
        <li>
          CineMatch is <strong>not offered in mainland China or Russia</strong>. Please
          don&rsquo;t use it from those countries or bypass the regional restriction.
        </li>
      </ul>

      <h2>3. Your account</h2>
      <p>
        You sign in with Google and are responsible for keeping that Google account
        secure. Don&rsquo;t share access to your account or impersonate anyone. You can
        delete your account at any time in Preferences → Privacy &amp; data. Deletion is
        permanent.
      </p>

      <h2>4. Acceptable use</h2>
      <ul>
        <li>Don&rsquo;t scrape, mass-download or resell data from the service.</li>
        <li>Don&rsquo;t try to disrupt, overload, reverse-engineer or break into the service.</li>
        <li>Don&rsquo;t use bots or scripts except through the normal interface at human pace.</li>
        <li>Don&rsquo;t use the service to break any law or anyone else&rsquo;s rights.</li>
      </ul>

      <h2>5. Third-party content</h2>
      <p>
        Movie data and artwork come from TMDB, watch-provider data from JustWatch via TMDB,
        ratings from IMDb, and trailers from YouTube. CineMatch is not endorsed or certified
        by any of them. Their content belongs to its owners and their terms apply to it.
        We don&rsquo;t guarantee it&rsquo;s accurate or complete.
      </p>

      <h2>6. Recommendations</h2>
      <p>
        Recommendations are automated suggestions for entertainment only, not professional
        advice. Age ratings and content warnings may be missing or wrong. Check them before
        you watch.
      </p>

      <h2>7. Disclaimer</h2>
      <p>
        The service is provided &ldquo;as is&rdquo; and &ldquo;as available&rdquo;. To the
        extent the law allows, we disclaim all warranties, express or implied, including
        merchantability, fitness for a particular purpose and non-infringement. We
        don&rsquo;t promise the service will be uninterrupted or error-free, and we may
        change or discontinue it.
      </p>

      <h2>8. Limitation of liability</h2>
      <p>
        To the extent the law allows, CineMatch and its operators are not liable for any
        indirect, incidental, special, consequential or punitive damages, or for lost data,
        profits or goodwill, arising from your use of the service. The service is free, so
        our total liability for any claim is limited to USD $0. Nothing in these Terms
        limits liability for death or personal injury caused by negligence, for fraud, or
        for anything else that can&rsquo;t be limited by law.
      </p>

      <h2>9. Suspension and termination</h2>
      <p>
        We may suspend or close accounts that break these Terms, abuse the service, or put
        other users at risk. Where reasonable, we&rsquo;ll tell you why. You can stop using
        CineMatch and delete your account at any time.
      </p>

      <h2>10. Intellectual property</h2>
      <p>
        The CineMatch interface, ranking logic and branding belong to us. We give you a
        personal, non-commercial, non-transferable, revocable licence to use the service.
        Third-party content remains its owners&rsquo; property.
      </p>

      <h2>11. Governing law and your local rights</h2>
      <p>
        These Terms are governed by the laws of the State of Florida, USA, without regard to
        conflict-of-law rules. If you&rsquo;re a consumer, you keep any protection that the
        mandatory laws of the country you live in give you. You may bring claims in your
        local courts where those laws allow. Nothing in these Terms affects your statutory
        rights.
      </p>

      <h2>12. Changes</h2>
      <p>
        If we change these Terms materially, we&rsquo;ll update the date above and ask you
        to accept the new version the next time you sign in. Changes don&rsquo;t apply to
        anything that happened before them.
      </p>

      <h2>13. Contact</h2>
      <p>
        Questions or complaints: <a href={`mailto:${CONTACT}`}>{CONTACT}</a>.
      </p>
    </LegalShell>
  );
}
