import type { Metadata } from "next";
import LegalShell from "@/components/ui/LegalShell";

export const metadata: Metadata = {
  title: "Privacy Policy",
  description: "How CineMatch collects, uses, and protects your data, and the choices you have.",
  alternates: { canonical: "/privacy" },
};

// Keep in sync with TERMS_VERSION in cinematchproapi/mongo_store.py.
const UPDATED = "2026-10-11";
const CONTACT = "class2t24@gmail.com";

export default function PrivacyPage() {
  return (
    <LegalShell title="Privacy Policy" updated={UPDATED}>
      <p>
        This policy explains what CineMatch collects, why, who it&rsquo;s shared with, how
        long it&rsquo;s kept, and the rights you have. It applies wherever you use CineMatch.
        Where local law gives you more protection, that law applies.
      </p>

      <h2>Who we are</h2>
      <p>
        CineMatch is a free, non-commercial movie-recommendation service run as a student
        project from Florida, USA. We are the &ldquo;controller&rdquo; (or &ldquo;data
        fiduciary&rdquo;) of your personal data. Contact us about privacy at{" "}
        <a href={`mailto:${CONTACT}`}>{CONTACT}</a>. This address is also our grievance
        contact for India.
      </p>

      <h2>What we collect</h2>
      <ul>
        <li>
          <strong>Account details from Google sign-in</strong>: your email address (your
          account identifier), display name and profile photo. We don&rsquo;t access your
          contacts, files or anything else in your Google account.
        </li>
        <li>
          <strong>Age confirmation</strong>: before sign-in we ask for your birth year
          (and month, if you turn 18 around now). We keep only the fact that you met the
          age requirement, when you confirmed it, and which version of our Terms you
          accepted. We never store your birth date.
        </li>
        <li>
          <strong>Taste preferences</strong>: languages, genres, region and (optionally)
          age group you choose during onboarding or in Preferences.
        </li>
        <li>
          <strong>Activity in the app</strong>: likes, loves, dislikes, watchlist changes,
          onboarding swipes, and which rows and titles you see and open. This is what
          powers your recommendations.
        </li>
        <li>
          <strong>Derived data</strong>: taste vectors and recommendation caches computed
          from the above.
        </li>
        <li>
          <strong>Technical data</strong>: your IP address and browser details reach our
          hosting providers with every request. We use the IP only in memory, for
          security and rate limiting, and don&rsquo;t write it to our database.
        </li>
      </ul>
      <p>
        We don&rsquo;t collect payment details, precise location, government IDs, or
        sensitive data such as health, religion or biometrics, and we don&rsquo;t use
        advertising trackers.
      </p>

      <h2>Why we use it, and our legal bases</h2>
      <ul>
        <li>
          <strong>To provide the service</strong> (your account, recommendations,
          watchlist, syncing across devices). Basis: performing our contract with you.
        </li>
        <li>
          <strong>To keep it secure</strong> (rate limiting, abuse prevention, debugging).
          Basis: our legitimate interest in a working, safe service.
        </li>
        <li>
          <strong>To improve recommendations</strong> using which rows people engage
          with, plus anonymous, cookieless traffic and performance statistics (Vercel
          Analytics and Speed Insights). Basis: legitimate interest. You can object by
          emailing us.
        </li>
        <li>
          <strong>To autoplay trailer previews</strong> from YouTube. Basis: your
          consent, which you can give or withdraw at any time in Preferences → Privacy
          &amp; data.
        </li>
      </ul>
      <p>
        We don&rsquo;t sell your personal information, &ldquo;share&rdquo; it for
        cross-context behavioural advertising, or use it to train models for anyone else.
      </p>

      <h2>How recommendations work</h2>
      <p>
        Recommendations are generated automatically from your preferences and ratings,
        titles with similar stories, what people with similar taste enjoyed, and IMDb
        ratings and popularity. They only decide which movies we suggest, which has no
        legal or similarly significant effect on you. You can steer them at any time by
        rating titles or changing your Preferences.
      </p>

      <h2>Cookies and device storage</h2>
      <ul>
        <li>
          <code>auth_token</code>: an httpOnly, Secure sign-in credential (7 days).
        </li>
        <li>
          <code>cm_auth</code>: a signed-in hint with no personal data (up to 30 days).
        </li>
        <li>
          <strong>Local storage</strong>: a copy of your session and recommendations so
          pages open instantly, your recent searches, your display name and photo, your
          age-screen result, your trailer-autoplay choice, and display settings such as
          whether TV shows open in CineMatch.
        </li>
      </ul>
      <p>
        All of these are strictly necessary for the service or remember a choice you
        made, so they don&rsquo;t require a consent banner. We set no advertising or
        cross-site tracking cookies. YouTube may set its own storage only when a trailer
        plays: either because you pressed Preview or Watch trailer, or after you
        allowed autoplay.
      </p>

      <h2>Who we share it with</h2>
      <p>We use these providers to run CineMatch. They process data on our behalf or as independent services:</p>
      <ul>
        <li><strong>MongoDB Atlas</strong>: database hosting.</li>
        <li><strong>Hugging Face</strong>: hosting for our recommendation server.</li>
        <li><strong>Vercel</strong>: website hosting and anonymous analytics.</li>
        <li>
          <strong>Google</strong>: sign-in (Google Identity Services) and trailer
          playback (YouTube, privacy-enhanced mode). Google&rsquo;s own privacy policy
          applies to those flows.
        </li>
        <li>
          <strong>TMDB</strong>: movie data and artwork. Your browser loads posters
          directly from TMDB&rsquo;s image servers, so TMDB receives your IP address.
          Watch-provider data comes from JustWatch via TMDB; ratings include IMDb data.
        </li>
        <li>
          <strong>AniList</strong>: anime details (scores, characters, airing times and official
          streaming links). Your browser loads character photos and cover art directly from
          AniList&rsquo;s image servers, so AniList receives your IP address.
        </li>
        <li>
          <strong>Wikidata, Wikipedia, MDBList and TVmaze</strong>: awards, box office,
          series order, &ldquo;About this film&rdquo; summaries, critic and audience scores,
          and TV air times. Our server looks these up by public title ids only; your
          browser never contacts them and nothing about you is sent.
        </li>
      </ul>
      <p>
        We may also disclose data if the law requires it, or to protect the rights and
        safety of our users or the service.
      </p>

      <h2>International transfers</h2>
      <p>
        Our providers store and process data mainly in the United States. If you&rsquo;re
        in the EEA, UK or Switzerland, transfers rely on the safeguards these providers
        offer, such as the EU&ndash;U.S. Data Privacy Framework or Standard Contractual
        Clauses. CineMatch is not offered in mainland China or Russia, whose laws require
        personal data to be kept inside those countries.
      </p>

      <h2>How long we keep it</h2>
      <ul>
        <li>Account, preferences, ratings and watchlist: until you delete your account.</li>
        <li>Row-engagement events: 180 days, then deleted automatically.</li>
        <li>Recommendation caches and sign-in sessions: up to 30 days after last use.</li>
        <li>
          After you delete your account, the records are erased immediately. Copies in
          our providers&rsquo; backups expire on their normal backup cycle.
        </li>
        <li>
          Aggregates that no longer identify anyone (such as &ldquo;people who liked X
          also liked Y&rdquo; counts) are rebuilt from the remaining data.
        </li>
      </ul>

      <h2>Your rights</h2>
      <p>Depending on where you live, you may have the right to:</p>
      <ul>
        <li>access your data and get a portable copy;</li>
        <li>correct it, or delete it and your account;</li>
        <li>object to or restrict processing based on legitimate interests;</li>
        <li>withdraw consent at any time, without affecting earlier processing;</li>
        <li>nominate someone to exercise your rights if you die or become incapacitated (India);</li>
        <li>not be discriminated against for using these rights; and</li>
        <li>
          complain to your data-protection authority (for example your EU/UK
          supervisory authority, India&rsquo;s Data Protection Board, or your US state
          Attorney General).
        </li>
      </ul>
      <p>
        <strong>Do it yourself:</strong> open Preferences → Privacy &amp; data to download
        your data, turn trailer autoplay on or off, or delete your account permanently.
        You can edit your preferences there too.
      </p>
      <p>
        For anything else, email <a href={`mailto:${CONTACT}`}>{CONTACT}</a>. We reply
        within 30 days and may need to confirm the request comes from your account&rsquo;s
        email address. Because we don&rsquo;t sell or share personal information, there is
        nothing to opt out of; a Global Privacy Control signal from your browser is
        treated as that opt-out.
      </p>

      <h2>Children</h2>
      <p>
        CineMatch is only for people aged 18 and over. We use an age screen before sign-in
        and don&rsquo;t knowingly collect data from anyone younger. If you believe a minor
        has an account, email us and we&rsquo;ll delete it.
      </p>

      <h2>Security</h2>
      <p>
        We use HTTPS everywhere, a strict Content-Security-Policy, signed and expiring
        sign-in tokens, httpOnly cookies and rate limits. No system is perfectly secure.
        If a breach affects your data, we&rsquo;ll notify you and the relevant
        authorities as the law requires. Please report vulnerabilities to the email
        above.
      </p>

      <h2>Changes</h2>
      <p>
        If we change this policy materially, we&rsquo;ll update the date above and tell you
        in the app or by email before the change applies to you.
      </p>
    </LegalShell>
  );
}
