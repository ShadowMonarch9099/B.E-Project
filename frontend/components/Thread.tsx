"use client";

import { useEffect, useState } from "react";
import { useDetails } from "@/lib/details";
import { LANG_NAME, percent } from "@/lib/format";
import type { AbstainPayload, AnswerPayload, ChatMessage, Citation, ErrorPayload, NearestPage, Understanding } from "@/lib/types";
import { Thinking } from "./Waiting";
import WhyRoute from "./WhyRoute";

export type OpenCitation = (c: Citation) => void;

export interface PendingAnswer {
  question: string;
  stage: "retrieving" | "understanding" | "rephrasing" | "answering";
  text: string;
  pages: number[]; // the pages the answer is being written from, once they are known
  showQuestion: boolean; // false once the server has stored (and returned) the question
}

function chipKey(c: Citation): string {
  return c.anchor === "paragraph" ? `${c.doc_id}:p${c.para_idx}` : `${c.doc_id}:${c.page_no}`;
}

function chipLabel(c: Citation): string {
  return c.label ?? (c.anchor === "paragraph" ? `¶ ${c.para_idx + 1}` : `p. ${c.page_no}`);
}

/** Questions the user can ask with one click. */
export function Suggestions({ items, onAsk, label }: { items: string[]; onAsk: (q: string) => void; label: string }) {
  if (items.length === 0) return null;
  return (
    <div className="suggest" role="group" aria-label={label}>
      <span className="suggest__label">{label}</span>
      {items.map((q) => (
        <button key={q} type="button" className="suggest__item" onClick={() => onAsk(q)}>
          {q}
        </button>
      ))}
    </div>
  );
}

// How a loose question was read, so a wrong reading is easy to spot and correct.
function ReadAs({ u }: { u?: Understanding }) {
  const { on: details } = useDetails();
  if (!u) return null;
  return (
    <>
      {u.understood && (
        <p className="read-as">
          Read as: <q>{u.understood}</q>
        </p>
      )}
      {details && u.searched.length > 0 && (
        <p className="msg-note">
          The first search was weak{u.first_score !== null ? ` (${u.first_score.toFixed(2)})` : ""}, so Sakshya also searched:{" "}
          {u.searched.map((s) => `“${s}”`).join(", ")}
          {u.rewrite_model ? ` (${u.rewrite_model})` : ""}.
        </p>
      )}
    </>
  );
}

// Stamp-style chips after a cited sentence; a dashed "check" mark when the page's OCR
// confidence is low (plan N3).
// With several documents searched, the chip names the file too.
export function CiteChips({ citations, onOpen, showFile }: { citations: Citation[]; onOpen: OpenCitation; showFile?: boolean }) {
  const { on: details } = useDetails();
  const seen = new Set<string>();
  const unique = citations.filter((c) => {
    const k = chipKey(c);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  return (
    <>
      {unique.map((c) => (
        <button
          key={chipKey(c)}
          type="button"
          className={`cite-chip${c.check_page ? " cite-chip--check" : ""}`}
          title={`${c.filename} · ${chipLabel(c)}${
            c.check_page
              ? details
                ? ` · scanned page, OCR confidence ${c.ocr_conf !== null ? percent(c.ocr_conf) : "low"}: check the page`
                : " · scanned page: check the figures on it"
              : ""
          }${c.cited_text ? `\n“${c.cited_text.slice(0, 160)}”` : ""}`}
          onClick={() => onOpen(c)}
        >
          {showFile && <span className="cite-chip__file">{c.filename.replace(/\.\w+$/, "")}</span>}
          {chipLabel(c)}
          {c.check_page && <span className="cite-chip__check">check</span>}
        </button>
      ))}
    </>
  );
}

function NearestList({ pages, onOpen }: { pages: NearestPage[]; onOpen: OpenCitation }) {
  if (pages.length === 0) return null;
  return (
    <ol className="nearest">
      {pages.map((p) => (
        <li key={`${p.doc_id}:${p.page_no}:${p.id}`}>
          <button type="button" className="nearest__item" onClick={() => onOpen(p)}>
            <span className="nearest__where">
              {p.filename} · {p.anchor === "paragraph" ? `¶ ${p.para_idx + 1}` : `p. ${p.page_no}`}
              {p.check_page && <span className="cite-chip__check">check</span>}
            </span>
            <span className="nearest__snippet">{p.snippet}</span>
          </button>
        </li>
      ))}
    </ol>
  );
}

const SCRIPT_NAME: Record<string, string> = { latin: "Latin letters", devanagari: "Devanagari" };

function fidelityNote(payload: AnswerPayload): string | null {
  const f = payload.fidelity;
  if (f && !f.repair && f.note) return f.note;
  if (!f || !f.repair) return null;
  const lang = LANG_NAME[f.expected.lang ?? ""] ?? f.expected.lang;
  const script = SCRIPT_NAME[f.expected.script ?? ""] ?? f.expected.script;
  if (f.repair === "transliterated") return `The model answered in the wrong script; Sakshya wrote it in ${script} (IndicXlit).`;
  if (f.repair === "rewritten")
    return `The model answered in ${LANG_NAME[f.found.lang ?? ""] ?? "another language"}; it rewrote its answer in ${lang} (${f.repair_model ?? "the answer model"}), keeping every figure.`;
  return `The model answered in ${LANG_NAME[f.found.lang ?? ""] ?? "another language"}; Sakshya translated it to ${lang}` +
    `${f.repair.includes("transliterated") ? `, in ${script}` : ""} (${f.repair_model ?? "machine translation"}).`;
}

/** The model's own page references ("[2]"), which become page labels once the answer is complete. */
function withoutMarkers(text: string): string {
  return text.replace(/\s*(?:\[[\d,;\s–-]+\]|【[^】]*】)/g, "").replace(/\s*[[【][^\]】]{0,12}$/, "");
}

/** The answer with its pages written out, so it still says where it comes from when pasted elsewhere. */
function answerAsText(parts: { text: string; devanagari: string | null; citations: Citation[] }[], devanagari: boolean): string {
  return parts
    .map((x) => {
      const where = [...new Set(x.citations.map((c) => `${c.filename}, ${chipLabel(c)}`))].join("; ");
      return ((devanagari && x.devanagari) || x.text) + (where ? ` [${where}]` : "");
    })
    .join("\n");
}

function CopyButton({ text }: { text: () => string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  useEffect(() => {
    if (state === "idle") return;
    const t = setTimeout(() => setState("idle"), 2000);
    return () => clearTimeout(t);
  }, [state]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text());
      setState("copied");
    } catch {
      setState("failed"); // the browser allows copying only on https or localhost
    }
  };
  return (
    <button type="button" className="btn-text" onClick={copy} aria-live="polite">
      {state === "copied" ? "Copied" : state === "failed" ? "Could not copy" : "Copy"}
    </button>
  );
}

function Answer({ payload, onOpen, showFile }: { payload: AnswerPayload; onOpen: OpenCitation; showFile?: boolean }) {
  const [devanagari, setDevanagari] = useState(false);
  // Answers stored before verification existed have segments instead of sentences.
  const parts = payload.sentences ?? (payload.segments ?? []).map((g) => ({ ...g, devanagari: null, original: null }));
  const hasDeva = parts.some((x) => x.devanagari);
  const { on: details } = useDetails();
  const note = fidelityNote(payload);
  const removed = payload.removed ?? [];
  return (
    <>
      {payload.off_question && <p className="msg-note msg-note--check">This may not answer your question. Check the page before you use it.</p>}
      <p className="answer-text">
        {parts.map((x, i) => (
          <span key={i} className="answer-seg" title={x.original ? `As the model wrote it: ${x.original}` : undefined}>
            {devanagari && x.devanagari ? x.devanagari : x.text}
            {x.citations.length > 0 && <CiteChips citations={x.citations} onOpen={onOpen} showFile={showFile} />}
            {"check" in x && x.check && (
              <span className="sentence-check" title="Sakshya could not confirm this sentence from the page it cites. Compare them before you use it.">
                check this sentence
              </span>
            )}
            {payload.sentences && i < parts.length - 1 ? " " : ""}
          </span>
        ))}
      </p>
      {payload.checking && (
        <p className="msg-note shimmer" role="status">
          Checking each sentence against its page
        </p>
      )}
      {payload.unchecked && <p className="msg-note">The sentences were not checked against their pages. Compare them before you use them.</p>}
      <div className="answer-tools">
        <CopyButton text={() => answerAsText(parts, devanagari)} />
        {hasDeva && (
          <button type="button" className="btn-text" aria-pressed={devanagari} onClick={() => setDevanagari((d) => !d)}>
            {devanagari ? "Show in English letters" : "Show in Devanagari"}
          </button>
        )}
      </div>
      {details && note && <p className="msg-note">{note}</p>}
      {payload.status === "cut_short" && <p className="msg-note">The answer was cut short before it finished.</p>}
      {details && (payload.verification?.numbers_fixed?.length ?? 0) > 0 && (
        <p className="msg-note">
          {payload.verification!.numbers_fixed!.map(([was, now]) => `“${was}” → “${now}”`).join(", ")}: figures rewritten exactly as
          the cited page has them.
        </p>
      )}
      {details && payload.fallback_used && (
        <p className="msg-note">Answered by {payload.model ?? "a fallback model"} because the first answer model could not answer.</p>
      )}
      {details && removed.length > 0 && (
        <details className="removed">
          <summary>
            {removed.length} {removed.length === 1 ? "sentence" : "sentences"} removed: not supported by a cited passage
          </summary>
          <ul>
            {removed.map((r, i) => (
              <li key={i}>
                <s>{r.text}</s>
                <span className="removed__why"> ({REMOVED_WHY[r.reason ?? ""] ?? "no supporting citation"})</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}

function AssistantMessage({
  m,
  onOpen,
  onRetry,
  onAsk,
  onAskAll,
  allDocuments,
}: {
  m: ChatMessage;
  onOpen: OpenCitation;
  onRetry?: () => void;
  onAsk: (question: string) => void;
  onAskAll?: () => void;
  allDocuments: boolean;
}) {
  const { on: details } = useDetails();
  const p = m.payload as AnswerPayload | AbstainPayload | ErrorPayload;
  if (m.status === "abstained" && p.kind === "abstain") {
    return (
      <div className="msg msg--assistant msg--abstain">
        <span className="stamp stamp--abstain" aria-hidden>
          Not found
        </span>
        <p className="answer-text">
          {p.unsupported
            ? "The answer could not be backed by the pages, so it is not shown. These pages came closest:"
            : `${allDocuments ? "Your documents do" : "This document does"} not seem to answer that. These pages came closest:`}
        </p>
        <ReadAs u={p.understanding} />
        {details && (
          <p className="msg-note">
            {p.unsupported
              ? `The answer model replied, but its answer was withheld: ${p.reason}`
              : `${p.reason}${p.reason.endsWith(".") ? "" : "."}`}
          </p>
        )}
        <NearestList pages={p.nearest} onOpen={onOpen} />
        {onAskAll && (
          <button type="button" className="btn-text" onClick={onAskAll}>
            Look in all documents
          </button>
        )}
        <Suggestions items={p.suggestions ?? []} onAsk={onAsk} label="This does cover" />
        {details && p.routing && <WhyRoute routing={p.routing} />}
      </div>
    );
  }
  if (m.status === "error" && p.kind === "error") {
    return (
      <div className="msg msg--assistant msg--error" role="alert">
        <p className="answer-text">{p.message}</p>
        {onRetry && p.code !== "not_configured" && (
          <button type="button" className="btn-text" onClick={onRetry}>
            Ask again
          </button>
        )}
        {p.nearest.length > 0 && (
          <>
            <p className="msg-note">Meanwhile, these pages matched best:</p>
            <NearestList pages={p.nearest} onOpen={onOpen} />
          </>
        )}
        {details && p.routing && <WhyRoute routing={p.routing} />}
      </div>
    );
  }
  if (m.status === "refused") {
    return (
      <div className="msg msg--assistant msg--error">
        <p className="answer-text">{m.content}</p>
      </div>
    );
  }
  return (
    <div className="msg msg--assistant">
      {p.kind === "answer" && <ReadAs u={p.understanding} />}
      {p.kind === "answer" ? <Answer payload={p} onOpen={onOpen} showFile={allDocuments} /> : <p className="answer-text">{m.content}</p>}
      {details && p.kind === "answer" && p.routing && <WhyRoute routing={p.routing} />}
    </div>
  );
}

const REMOVED_WHY: Record<string, string> = {
  no_citation: "no supporting citation",
  number_not_in_passage: "a number that is not in the cited passage",
  not_entailed: "not entailed by its passage",
};

export default function Thread({
  messages,
  pending,
  error,
  stopped,
  onOpen,
  onRetry,
  onAskAll,
  allDocuments,
}: {
  messages: ChatMessage[];
  pending: PendingAnswer | null;
  error: string | null;
  stopped: boolean;
  onOpen: OpenCitation;
  onRetry: (question: string) => void;
  onAskAll?: (question: string) => void; // set when one of several documents is searched
  allDocuments: boolean;
}) {
  return (
    <ol className="thread" aria-live="polite">
      {messages.map((m, i) => {
        const prevUser = messages
          .slice(0, i)
          .reverse()
          .find((x) => x.role === "user");
        return (
          <li key={m.id} className={`thread__item thread__item--${m.role}`}>
            {m.role === "user" ? (
              <div className="msg msg--user">{m.content}</div>
            ) : (
              <AssistantMessage
                m={m}
                onOpen={onOpen}
                onRetry={prevUser ? () => onRetry(prevUser.content) : undefined}
                onAsk={onRetry}
                onAskAll={onAskAll && prevUser ? () => onAskAll(prevUser.content) : undefined}
                allDocuments={allDocuments}
              />
            )}
          </li>
        );
      })}
      {pending && (
        <>
          {pending.showQuestion && (
            <li className="thread__item thread__item--user">
              <div className="msg msg--user">{pending.question}</div>
            </li>
          )}
          <li className="thread__item thread__item--assistant">
            <div className="msg msg--assistant msg--streaming" aria-busy="true">
              {pending.text ? (
                <p className="answer-text">
                  {withoutMarkers(pending.text)}
                  <span className="caret" aria-hidden />
                </p>
              ) : (
                <Thinking pending={pending} allDocuments={allDocuments} />
              )}
            </div>
          </li>
        </>
      )}
      {(stopped || messages.at(-1)?.role === "user") && !pending && !error && (
        <li className="thread__item">
          <p className="msg-note">{stopped ? "You stopped this answer." : "This question was not answered. Ask it again."}</p>
        </li>
      )}
      {error && (
        <li className="thread__item thread__item--assistant">
          <div className="msg msg--assistant msg--error" role="alert">
            <p className="answer-text">{error}</p>
          </div>
        </li>
      )}
    </ol>
  );
}
