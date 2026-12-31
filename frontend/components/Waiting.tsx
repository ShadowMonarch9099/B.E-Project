"use client";

import { useEffect, useState } from "react";
import { percent, statusText } from "@/lib/format";
import type { DocSummary } from "@/lib/types";
import type { PendingAnswer } from "./Thread";

/** A sheet of paper with a light passing over its lines, as when a page is scanned. */
export function ScanningSheet({ small = false }: { small?: boolean }) {
  return (
    <span className={`scan${small ? " scan--small" : ""}`} aria-hidden>
      <i /><i /><i /><i /><i />
      <b />
    </span>
  );
}

function useSeconds(): number {
  const [s, setS] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setS((x) => x + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return s;
}

/** Shown in place of the answer until its first words arrive: the steps the server reports, as they happen. */
export function Thinking({ pending, allDocuments }: { pending: PendingAnswer; allDocuments: boolean }) {
  const seconds = useSeconds();
  const writing = pending.stage === "answering";
  const search =
    pending.stage === "understanding"
      ? "Connecting this to your last question"
      : pending.stage === "rephrasing"
        ? "Trying other wordings"
        : allDocuments
          ? "Searching your documents"
          : "Searching the document";
  const pages = pending.pages.length ? `: ${pending.pages.map((p) => `p. ${p}`).join(", ")}` : "";
  return (
    <div className="thinking">
      <p className={`thinking__step${writing ? " is-done" : " is-now"}`}>
        <span className="thinking__mark" aria-hidden />
        <span className="thinking__text">{writing ? "Found the closest pages" : search}</span>
      </p>
      {writing && (
        <p className="thinking__step is-now">
          <span className="thinking__mark" aria-hidden />
          <span className="thinking__text">
            Reading{pages || " them"}
          </span>
        </p>
      )}
      <span className="thinking__lines" aria-hidden>
        <i /><i /><i />
      </span>
      {seconds >= 12 && <p className="thinking__note">Still working. This can take half a minute, or longer while a document is being read.</p>}
    </div>
  );
}

/** The middle pane while the first documents are being read. */
export function ReadingDocuments({ docs, uploading }: { docs: DocSummary[]; uploading: boolean }) {
  const now = docs.find((d) => d.status === "processing") ?? docs.find((d) => d.status === "queued");
  const failed = !now && !uploading && docs.some((d) => d.status === "failed");
  if (failed) {
    return (
      <div className="conversation__empty">
        <p className="conversation__lead">This file could not be read</p>
        <p>Try adding it again, or add another PDF, Word file or image.</p>
      </div>
    );
  }
  const { done, total } = now?.progress ?? { done: 0, total: 0 };
  return (
    <div className="conversation__empty reading" role="status">
      <ScanningSheet />
      <p className="conversation__lead">{now ? "Reading your document" : uploading ? "Adding your document" : "Getting ready"}</p>
      {now && (
        <>
          <p className="reading__file">{now.filename}</p>
          <div className={`bar ${total > 0 ? "bar--progress" : "bar--indeterminate"}`} aria-hidden>
            <span style={total > 0 ? { width: percent(done / total) } : undefined} />
          </div>
          <p className="reading__status">{statusText(now)}</p>
        </>
      )}
      <p>You can ask questions as soon as it is ready. Scanned pages take a little longer.</p>
    </div>
  );
}
