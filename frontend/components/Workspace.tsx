"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { clearAllDocuments, deleteDocument, getHealth, listDocuments, reindexDocument, uploadDocument } from "@/lib/api";
import { useDetails, useMedia } from "@/lib/details";
import { isPending } from "@/lib/format";
import { createLimiter } from "@/lib/limit";
import type { Citation, DocSummary, Health, UploadItem } from "@/lib/types";
import Chat from "./Chat";
import ConfirmDialog, { type Confirm } from "./ConfirmDialog";
import DocDetails from "./DocDetails";
import Library, { Dropzone } from "./Library";
import PdfViewer, { type ViewerTarget } from "./PdfViewer";
import { ReadingDocuments, ScanningSheet } from "./Waiting";

const DEFAULT_LIMITS = { max_file_mb: 200, max_files: 20 };
const POLL_MS = 1500;
const RETRY_MS = 5000; // while the server does not answer
const NOTICE_MS = 8000;

// Large files are held in memory while the backend reads them, so upload two at a time.
const uploadSlot = createLimiter(2);

// The app: documents on the left, the conversation in the middle, the cited page on the
// right (on narrower screens the page opens over the conversation).
export default function Workspace() {
  const { on: details } = useDetails();
  const wide = useMedia("(min-width: 1180px)");
  const [drawer, setDrawer] = useState(false); // the document list on a phone
  const [confirm, setConfirm] = useState<Confirm | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [docs, setDocs] = useState<DocSummary[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [notice, setNotice] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [askAll, setAskAll] = useState(false); // search every document instead of the selected one
  const [carry, setCarry] = useState<string | null>(null); // a question moved to "All documents"
  const [viewer, setViewer] = useState<ViewerTarget | null>(null);
  const [detailsDoc, setDetailsDoc] = useState<DocSummary | null>(null);

  const readingRef = useRef(new Set<string>()); // documents still being read at the last look

  const refresh = useCallback(async () => {
    try {
      const next = await listDocuments();
      const reading = readingRef.current;
      const ready = next.filter((d) => d.status === "indexed" && reading.has(d.id));
      readingRef.current = new Set(next.filter((d) => d.status === "queued" || d.status === "processing").map((d) => d.id));
      if (ready.length) setNotice(ready.length === 1 ? `“${ready[0].filename}” is ready. Pick it to ask about it.` : `${ready.length} documents are ready.`);
      setDocs(next);
      setListError(null);
    } catch (e) {
      setListError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let live = true;
    const connect = async () => {
      try {
        const h = await getHealth();
        if (!live) return;
        setHealth(h);
        setOffline(false);
        if (h.database.available) return refresh();
      } catch {
        if (!live) return;
        setOffline(true);
      }
      timer = setTimeout(connect, RETRY_MS); // it may only be starting; come back without a reload
    };
    refresh(); // do not wait for the health check, which is slow while the models load
    connect();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [refresh]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), NOTICE_MS);
    return () => clearTimeout(t);
  }, [notice]);

  // Ask again while the models load, so "Ready" means that a question is answered at full speed.
  const loadingModels = health?.models ? !health.models.done : false;
  useEffect(() => {
    if (!loadingModels) return;
    const t = setTimeout(() => getHealth().then(setHealth).catch(() => setHealth((h) => (h ? { ...h } : h))), POLL_MS);
    return () => clearTimeout(t);
  }, [loadingModels, health]);

  // Poll while any document is still being read.
  const anyPending = docs?.some((d) => isPending(d)) ?? false;
  useEffect(() => {
    if (!anyPending) return;
    const t = setTimeout(refresh, POLL_MS);
    return () => clearTimeout(t);
  }, [anyPending, docs, refresh]);

  const limits = health?.limits ?? DEFAULT_LIMITS;

  const setUpload = useCallback((id: string, next: UploadItem | null) => {
    setUploads((prev) => (next ? prev.map((u) => (u.id === id ? next : u)) : prev.filter((u) => u.id !== id)));
  }, []);

  const handleFiles = useCallback(
    (list: FileList | null) => {
      if (!list || list.length === 0) return;
      let picked = Array.from(list);
      setNotice(null);
      if (picked.length > limits.max_files) {
        setNotice(`Only the first ${limits.max_files} files were taken. Add the rest in another batch.`);
        picked = picked.slice(0, limits.max_files);
      }
      const batch: UploadItem[] = picked.map((f) => ({ id: crypto.randomUUID(), name: f.name, size: f.size, state: "queued" }));
      setUploads((prev) => [...batch, ...prev]);

      picked.forEach((file, i) => {
        const base = { id: batch[i].id, name: file.name, size: file.size };
        if (file.size > limits.max_file_mb * 1024 * 1024) {
          setUpload(base.id, { ...base, state: "error", message: `Larger than ${limits.max_file_mb} MB.` });
          return;
        }
        uploadSlot(() => {
          setUpload(base.id, { ...base, state: "uploading", progress: 0 });
          return uploadDocument(file, (fraction) =>
            setUpload(base.id, fraction < 1 ? { ...base, state: "uploading", progress: fraction } : { ...base, state: "analysing" }),
          );
        })
          .then((res) => {
            if (res.kind === "rejected") {
              setUpload(base.id, { ...base, state: "rejected", detail: res.detail, detection: res.detection });
              return;
            }
            setUpload(base.id, null);
            if (res.duplicate) setNotice(`${file.name} is already here as “${res.document.filename}”.`);
            setDocs((prev) => [res.document, ...(prev ?? []).filter((d) => d.id !== res.document.id)]);
          })
          .catch((err: Error) => setUpload(base.id, { ...base, state: "error", message: err.message }));
      });
    },
    [limits, setUpload],
  );

  const withBusy = async (id: string, task: () => Promise<void>) => {
    setBusy((b) => new Set(b).add(id));
    try {
      await task();
    } catch (e) {
      setNotice((e as Error).message);
    } finally {
      setBusy((b) => {
        const next = new Set(b);
        next.delete(id);
        return next;
      });
    }
  };

  const remove = (doc: DocSummary) =>
    setConfirm({
      title: "Delete this document?",
      body: `“${doc.filename}” and its conversations will be removed. This cannot be undone.`,
      action: "Delete",
      onConfirm: () =>
        withBusy(doc.id, async () => {
          await deleteDocument(doc.id);
          setDocs((prev) => (prev ?? []).filter((d) => d.id !== doc.id));
          setViewer((v) => (v?.docId === doc.id ? null : v));
        }),
    });

  const reindex = (doc: DocSummary) =>
    withBusy(doc.id, async () => {
      const next = await reindexDocument(doc.id);
      setDocs((prev) => (prev ?? []).map((d) => (d.id === doc.id ? next : d)));
      setDetailsDoc(null);
    });

  const clearAll = () => {
    const n = docs?.length ?? 0;
    if (!n) return;
    setConfirm({
      title: n === 1 ? "Delete your document?" : `Delete all ${n} documents?`,
      body: "Every document and conversation will be removed. This cannot be undone.",
      action: n === 1 ? "Delete" : "Delete all",
      onConfirm: deleteEverything,
    });
  };

  const deleteEverything = async () => {
    try {
      await clearAllDocuments();
      setDocs([]);
      setSelectedId(null);
      setViewer(null);
      setNotice(null);
    } catch (e) {
      setNotice((e as Error).message);
    }
  };

  // A page chip, a nearest page or "View document" opens the page with the passage highlighted.
  const openCitation = useCallback((c: Citation) => {
    setViewer({
      docId: c.doc_id,
      filename: c.filename,
      page: c.page_no,
      anchor: c.anchor,
      boxes: c.bbox ?? [],
      label: c.anchor === "paragraph" ? `¶ ${c.para_idx + 1}` : `p. ${c.page_no}`,
      paraIdx: c.para_idx,
      citedText: c.cited_text,
      checkPage: c.check_page,
      ocrConf: c.ocr_conf,
    });
  }, []);
  const openDocument = (d: DocSummary) =>
    setViewer({ docId: d.id, filename: d.filename, page: 1, anchor: d.anchor, boxes: [], label: "p. 1" });

  const all = docs ?? [];
  const indexed = all.filter((d) => d.status === "indexed");
  const selected = indexed.find((d) => d.id === selectedId) ?? indexed[0] ?? null;
  const searchAll = askAll && indexed.length > 1;
  // Stay with the document on screen when another one becomes ready.
  const shownId = selected?.id ?? null;
  useEffect(() => {
    setSelectedId(shownId);
  }, [shownId]);
  const empty = docs !== null && all.length === 0 && uploads.length === 0;
  const dbDown = health ? !health.database.available : false;

  const connecting = docs === null && !offline && !dbDown && !listError;
  const closeDrawer = () => setDrawer(false);

  return (
    <div className="app">
      <header className="app__header">
        <div className="brand">
          <span className="wordmark">Sakshya</span>
          <span className="stamp stamp--brand" lang="hi" aria-label="साक्ष्य, evidence">
            साक्ष्य
          </span>
        </div>
        <div className="app__side">
          {loadingModels && !offline && (
            <span className="status" role="status" title="The first answers may take longer until this is done">
              <span className="status__spin" aria-hidden />
              Getting ready…
            </span>
          )}
          {!empty && !connecting && (
            <button type="button" className="btn app__menu" aria-expanded={drawer} aria-controls="library" onClick={() => setDrawer((d) => !d)}>
              {drawer ? "Close" : "Documents"}
            </button>
          )}
        </div>
      </header>

      {(offline || dbDown || listError || notice) && (
        <div className="app__notices" role="status">
          {offline || dbDown || listError ? (
            <p className="notice notice--warn">
              {offline
                ? "Sakshya is not responding. Trying to reconnect…"
                : dbDown
                  ? "Your documents are not available right now. Trying again…"
                  : listError}
              {details && dbDown && <code>docker compose up -d db</code>}
            </p>
          ) : (
            <p className="notice">
              {notice}
              <button type="button" className="btn-text notice__close" onClick={() => setNotice(null)} aria-label="Dismiss">
                ×
              </button>
            </p>
          )}
        </div>
      )}

      {docs === null ? (
        <main className="fullpage" role="status">
          <ScanningSheet />
          <p>{connecting ? "Opening your documents…" : "Waiting for Sakshya…"}</p>
        </main>
      ) : empty ? (
        <main className="welcome">
          <p className="eyebrow">English · हिंदी · मराठी</p>
          <h1>
            Ask your documents. <span className="nowrap">Check the page.</span>
          </h1>
          <p className="lede">
            Add a PDF, a Word file or a scan and ask about it in your own words. Every answer shows the page it comes
            from.
          </p>
          <Dropzone compact={false} maxFileMb={limits.max_file_mb} onFiles={handleFiles} />
        </main>
      ) : (
        <main className={`shell${wide ? " shell--wide" : ""}${drawer ? " shell--drawer" : ""}`}>
          <div className="shell__backdrop" onClick={closeDrawer} aria-hidden />
          <Library
            docs={all}
            uploads={uploads}
            selectedId={searchAll ? null : (selected?.id ?? null)}
            allSelected={searchAll}
            onSelectAll={() => {
              setAskAll(true);
              setViewer(null);
              closeDrawer();
            }}
            busy={busy}
            maxFileMb={limits.max_file_mb}
            onFiles={handleFiles}
            onSelect={(d) => {
              setSelectedId(d.id);
              if (viewer?.docId !== d.id) setViewer(null); // not another document's page beside this one
              setAskAll(false);
              closeDrawer();
            }}
            onOpen={(d) => {
              openDocument(d);
              closeDrawer();
            }}
            onDelete={remove}
            onDetails={setDetailsDoc}
            onDismissUpload={(id) => setUpload(id, null)}
            onClearAll={clearAll}
          />
          {selected ? (
            <Chat
              key={searchAll ? "all" : selected.id}
              doc={searchAll ? null : selected}
              docCount={indexed.length}
              llm={health?.llm}
              firstQuestion={carry}
              onFirstQuestionTaken={() => setCarry(null)}
              onOpen={openCitation}
              onOpenDocument={() => openDocument(selected)}
              onAskAll={(question) => {
                setCarry(question);
                setAskAll(true);
              }}
            />
          ) : (
            <section className="conversation conversation--waiting">
              <ReadingDocuments docs={all} uploading={uploads.some((u) => u.state !== "error" && u.state !== "rejected")} />
            </section>
          )}
          {wide && (
            <aside className="evidence" aria-label="Cited page">
              {viewer ? (
                <PdfViewer target={viewer} onClose={() => setViewer(null)} inline />
              ) : (
                <div className="evidence__empty">
                  <span className="stamp evidence__stamp" aria-hidden>
                    p. 4
                  </span>
                  <p className="evidence__title">The cited page opens here</p>
                  <p>Click a page chip in an answer to see the original page with the passage highlighted.</p>
                </div>
              )}
            </aside>
          )}
        </main>
      )}

      {viewer && !wide && <PdfViewer target={viewer} onClose={() => setViewer(null)} />}
      {confirm && <ConfirmDialog ask={confirm} onClose={() => setConfirm(null)} />}
      {detailsDoc && <DocDetails doc={detailsDoc} onClose={() => setDetailsDoc(null)} onReindex={() => reindex(detailsDoc)} />}
    </div>
  );
}
