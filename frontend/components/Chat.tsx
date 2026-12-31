"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { askQuestion, createConversation, getSuggestions, latestConversation } from "@/lib/api";
import type { AnswerPayload, ChatMessage, Conversation, DocSummary, LlmStatus } from "@/lib/types";
import AskBar from "./AskBar";
import Thread, { Suggestions, type OpenCitation, type PendingAnswer } from "./Thread";

// The conversation about the selected document, or about all of them (doc null): its latest
// thread, then the ask bar. Questions to start from come from the text of the document.
/** An answer whose sentence check never arrived (the page or the server was closed) says so. */
function settleCheck(m: ChatMessage): ChatMessage {
  const p = m.payload as Partial<AnswerPayload>;
  return p?.checking ? ({ ...m, payload: { ...p, checking: false, unchecked: true } } as ChatMessage) : m;
}

export default function Chat({
  doc,
  docCount,
  llm,
  firstQuestion,
  onFirstQuestionTaken,
  onOpen,
  onOpenDocument,
  onAskAll,
}: {
  doc: DocSummary | null;
  docCount: number;
  llm?: LlmStatus;
  firstQuestion: string | null; // asked as soon as the conversation is open (moved here from one document)
  onFirstQuestionTaken: () => void;
  onAskAll: (question: string) => void;
  onOpen: OpenCitation;
  onOpenDocument: () => void;
}) {
  const [conv, setConv] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [pending, setPending] = useState<PendingAnswer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const runRef = useRef(0);
  const docId = doc?.id ?? null;
  const [starters, setStarters] = useState<string[]>([]);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let live = true;
    setConv(null);
    setMessages([]);
    setError(null);
    setLoaded(false);
    latestConversation(docId)
      .then((c) => {
        if (!live) return;
        setConv(c);
        setMessages((c?.messages ?? []).map(settleCheck));
      })
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setLoaded(true));
    return () => {
      live = false;
    };
  }, [docId]);

  // Suggestions follow the language of the last question; before one, that of the document.
  const lastAsked = messages.filter((m) => m.role === "user").at(-1)?.content;
  useEffect(() => {
    let live = true;
    getSuggestions(docId, lastAsked)
      .then((s) => live && setStarters(s))
      .catch(() => live && setStarters([])); // starters are a convenience; the ask bar still works
    return () => {
      live = false;
    };
  }, [docId, lastAsked]);

  // Keep the newest message in view.
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [messages.length, pending?.text.length, pending]);

  const ask = useCallback(
    async (question: string) => {
      if (pending) return false;
      const run = ++runRef.current; // the check of an earlier answer may still be arriving
      setError(null);
      setPending({ question, stage: "retrieving", text: "", showQuestion: true });
      try {
        const c = conv ?? (await createConversation(docId));
        if (!conv) setConv(c);
        abortRef.current = new AbortController();
        await askQuestion(c.id, question, {
          signal: abortRef.current.signal,
          onEvent: (event, data) => {
            if (event === "status") {
              if (data.user_message) {
                setMessages((prev) => [...prev, data.user_message as ChatMessage]);
                setPending((p) => (p ? { ...p, showQuestion: false } : p));
              }
              const stage = data.stage as PendingAnswer["stage"];
              setPending((p) => (p ? { ...p, stage } : p));
            } else if (event === "delta") {
              setPending((p) => (p ? { ...p, stage: "answering", text: p.text + String(data.text ?? "") } : p));
            } else if (event === "answer") {
              setMessages((prev) => [...prev, data as unknown as ChatMessage]);
              setPending(null);
            } else if (event === "checked") {
              const { id, payload } = data as unknown as { id: number; payload: Partial<AnswerPayload> };
              setMessages((prev) => prev.map((m) => (m.id === id ? ({ ...m, payload: { ...m.payload, ...payload, unchecked: false } } as ChatMessage) : m)));
            } else if (event === "error") {
              setError(String(data.message ?? "Something went wrong."));
              setPending(null);
            }
          },
        });
      } catch (e) {
        if (run === runRef.current) setError((e as Error).message);
      } finally {
        setMessages((prev) => prev.map(settleCheck)); // the stream has ended, with or without the marks
        if (run === runRef.current) {
          setPending(null);
          abortRef.current = null;
        }
      }
      return true;
    },
    [conv, docId, pending],
  );

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (!loaded || !firstQuestion) return;
    onFirstQuestionTaken();
    ask(firstQuestion);
  }, [loaded, firstQuestion, onFirstQuestionTaken, ask]);

  const newConversation = () => {
    setConv(null);
    setMessages([]);
    setError(null);
  };

  const asked = new Set(messages.filter((m) => m.role === "user").map((m) => m.content));
  const more = starters.filter((s) => !asked.has(s)).slice(0, 3);
  const last = messages[messages.length - 1];
  const showMore = !pending && !error && last?.role === "assistant" && last.status === "complete";

  const pages = !doc ? `Searching all ${docCount} documents` : doc.anchor === "paragraph" ? "Word document" : doc.page_count ? `${doc.page_count} pages` : "";
  return (
    <section className="conversation" aria-label="Conversation">
      <header className="conversation__head">
        <div className="conversation__title">
          <span className="stamp docrow__stamp" aria-hidden>
            {doc ? doc.stamp : "ALL"}
          </span>
          <div>
            <h2 className="conversation__name" title={doc?.filename}>
              {doc ? doc.filename : "All documents"}
            </h2>
            {pages && <p className="conversation__meta">{pages}</p>}
          </div>
        </div>
        <div className="conversation__actions">
          {doc && (doc.has_viewer || doc.anchor === "paragraph") && (
            <button type="button" className="btn-text" onClick={onOpenDocument}>
              View document
            </button>
          )}
          {messages.length > 0 && !pending && (
            <button type="button" className="btn-text" onClick={newConversation}>
              New conversation
            </button>
          )}
        </div>
      </header>

      <div className="conversation__scroll" ref={scrollRef}>
        {messages.length === 0 && !pending && !error ? (
          <div className="conversation__empty">
            <p className="conversation__lead">
              {doc ? "Ask anything about this document." : "Ask across all your documents."}
            </p>
            <p>
              A few words are enough, in any mix of English, हिंदी and मराठी. Every sentence of the answer links to
              the page it comes from.
            </p>
            <Suggestions items={starters} onAsk={ask} label="Start with" />
          </div>
        ) : (
          <>
            <Thread
              messages={messages}
              pending={pending}
              error={error}
              onOpen={onOpen}
              onRetry={ask}
              allDocuments={!doc}
              onAskAll={doc && docCount > 1 ? onAskAll : undefined}
            />
            {showMore && (
              <div className="thread thread__more">
                <Suggestions items={more} onAsk={ask} label="You could also ask" />
              </div>
            )}
          </>
        )}
      </div>

      <AskBar
        onAsk={ask}
        busy={pending !== null}
        llm={llm}
        placeholder={messages.length > 0 ? "Ask a follow-up, or something new…" : undefined}
      />
    </section>
  );
}
