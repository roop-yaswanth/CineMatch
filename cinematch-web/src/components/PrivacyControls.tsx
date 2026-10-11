"use client";

import { useState } from "react";
import Link from "next/link";
import { apiDeleteAccount, apiExportAccount } from "@/lib/api";
import { setTrailerConsent, useTrailerConsent, wipeLocalAppData } from "@/lib/privacy";

/**
 * Self-serve privacy rights inside Preferences: trailer autoplay consent,
 * a copy of your data (access / portability) and account deletion
 * (erasure). Withdrawing consent is as easy as giving it.
 */
export default function PrivacyControls() {
  const trailerConsent = useTrailerConsent();
  const [exporting, setExporting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState("");

  const download = async () => {
    setError("");
    setExporting(true);
    try {
      const blob = await apiExportAccount();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "cinematch-data.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    } catch {
      setError("Couldn't prepare your data. Please try again in a minute.");
    } finally {
      setExporting(false);
    }
  };

  const remove = async () => {
    setError("");
    setDeleting(true);
    try {
      await apiDeleteAccount();
      wipeLocalAppData();
      window.location.replace("/login?deleted=1");
    } catch {
      setDeleting(false);
      setError("Couldn't delete your account right now. Please try again, or email us from the Privacy Policy.");
    }
  };

  return (
    <div className="privacy-controls">
      <div className="privacy-row">
        <div className="privacy-row-text">
          <p className="privacy-row-title">Autoplay trailer previews</p>
          <p className="privacy-row-desc">
            Previews stream from YouTube (Google), which may store data on your device.
          </p>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={trailerConsent === "granted"}
          aria-label="Autoplay trailer previews"
          className={`privacy-switch${trailerConsent === "granted" ? " is-on" : ""}`}
          onClick={() => setTrailerConsent(trailerConsent === "granted" ? "denied" : "granted")}
        >
          <span aria-hidden="true" />
        </button>
      </div>

      <div className="privacy-row">
        <div className="privacy-row-text">
          <p className="privacy-row-title">Download your data</p>
          <p className="privacy-row-desc">Your profile, ratings, watchlist and activity as a JSON file.</p>
        </div>
        <button type="button" className="glass-pill privacy-action" onClick={download} disabled={exporting}>
          {exporting ? "Preparing…" : "Download"}
        </button>
      </div>

      <div className="privacy-row">
        <div className="privacy-row-text">
          <p className="privacy-row-title">Delete account</p>
          <p className="privacy-row-desc">
            Permanently erases your account, ratings, watchlist and history.
          </p>
        </div>
        {!confirmDelete && (
          <button type="button" className="glass-pill privacy-action privacy-action--danger" onClick={() => setConfirmDelete(true)}>
            Delete…
          </button>
        )}
      </div>

      {confirmDelete && (
        <div className="privacy-confirm" role="alertdialog" aria-label="Confirm account deletion">
          <p>This can&rsquo;t be undone. Your recommendations will start from scratch if you sign up again.</p>
          <div className="privacy-confirm-actions">
            <button type="button" className="glass-pill privacy-action" onClick={() => setConfirmDelete(false)} disabled={deleting}>
              Cancel
            </button>
            <button type="button" className="glass-pill privacy-action privacy-action--danger" onClick={remove} disabled={deleting}>
              {deleting ? "Deleting…" : "Delete permanently"}
            </button>
          </div>
        </div>
      )}

      {error && <p className="privacy-error" role="alert">{error}</p>}

      <p className="privacy-row-desc">
        Read how we handle your data in the <Link href="/privacy">Privacy Policy</Link>.
      </p>
    </div>
  );
}
