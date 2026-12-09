import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Menu } from "lucide-react";
import {
  askQuestion,
  deleteIndexedDocument,
  getDocuments,
  getHealth,
  getUploadedPdf,
  uploadPdfWithProgress,
} from "./api";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { DocumentLibrary } from "./components/DocumentLibrary";
import { DocumentViewer } from "./components/DocumentViewer";
import { InfoModal } from "./components/InfoModal";
import { Sidebar } from "./components/Sidebar";
import { WelcomeScreen } from "./components/WelcomeScreen";
import {
  clearAllCachedPdfs,
  deletePdfFromCache,
  getPdfFromCache,
  loadChatThreads,
  saveChatThreads,
  savePdfToCache,
} from "./storage/workspaceStorage";
import type {
  ApiStatus,
  ChatMessage,
  ChatThread,
  Citation,
  IndexedDocument,
  SidebarTab,
  UploadTask,
  WorkspaceView,
} from "./types";
import { getDocumentKey } from "./types";

type ConfirmState =
  | { kind: "delete-thread"; thread: ChatThread }
  | { kind: "delete-document"; doc: IndexedDocument }
  | { kind: "clear-all-cache" }
  | null;

function createUid(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function makeEmptyThread(sourceFilter = "", title = "New conversation"): ChatThread {
  const now = new Date().toISOString();
  return {
    id: createUid(),
    title,
    sourceFilter,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function getCacheKeysForDocument(doc: IndexedDocument): string[] {
  return [doc.document_id ?? "", doc.source ?? "", doc.filename ?? ""].filter(Boolean);
}

export function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState("");

  const [activeView, setActiveView] = useState<WorkspaceView>("home");
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("files");
  const [sidebarOpenMobile, setSidebarOpenMobile] = useState(false);

  const [openTabs, setOpenTabs] = useState<IndexedDocument[]>([]);
  const [activeDocKey, setActiveDocKey] = useState<string | null>(null);
  const [assistantOpen, setAssistantOpen] = useState(true);

  const [targetPage, setTargetPage] = useState(1);
  const [pageJumpTick, setPageJumpTick] = useState(0);
  const [pdfBlob, setPdfBlob] = useState<Blob | null>(null);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [cachedDocKeys, setCachedDocKeys] = useState<Set<string>>(new Set());

  const [uploadTasks, setUploadTasks] = useState<UploadTask[]>([]);
  const [threads, setThreads] = useState<ChatThread[]>(() => loadChatThreads());
  const [activeThreadId, setActiveThreadId] = useState<string | null>(
    () => loadChatThreads()[0]?.id ?? null,
  );
  const [chatBusy, setChatBusy] = useState(false);

  const [confirmState, setConfirmState] = useState<ConfirmState>(null);
  const [infoModal, setInfoModal] = useState<"settings" | "support" | null>(null);

  const initializedViewRef = useRef(false);
  const hiddenUploadInputRef = useRef<HTMLInputElement | null>(null);

  const activeDocument = useMemo(() => {
    if (!activeDocKey) return null;
    return (
      openTabs.find((doc) => getDocumentKey(doc) === activeDocKey) ??
      documents.find((doc) => getDocumentKey(doc) === activeDocKey) ??
      null
    );
  }, [activeDocKey, openTabs, documents]);

  const activeThread = useMemo(() => {
    if (!activeThreadId) return null;
    return threads.find((t) => t.id === activeThreadId) ?? null;
  }, [threads, activeThreadId]);

  useEffect(() => {
    saveChatThreads(threads);
  }, [threads]);

  const checkCachedStatuses = useCallback(async (docs: IndexedDocument[]) => {
    const next = new Set<string>();
    await Promise.all(
      docs.map(async (doc) => {
        const blob = await getPdfFromCache(getCacheKeysForDocument(doc));
        if (blob) next.add(getDocumentKey(doc));
      }),
    );
    setCachedDocKeys(next);
  }, []);

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true);
    setDocsError("");
    try {
      const response = await getDocuments();
      setDocuments(response.documents);
      void checkCachedStatuses(response.documents);

      // Sync open tabs with latest backend metadata.
      setOpenTabs((prevTabs) =>
        prevTabs
          .map((tab) => {
            const key = getDocumentKey(tab);
            return (
              response.documents.find((d) => getDocumentKey(d) === key) ??
              response.documents.find((d) => d.source && d.source === tab.source) ??
              tab
            );
          })
          .filter((tab) =>
            response.documents.some((d) => getDocumentKey(d) === getDocumentKey(tab)),
          ),
      );

      // Initial landing state: State 1 (Home) when empty, State 2 (Workspace) when documents exist.
      if (!initializedViewRef.current) {
        initializedViewRef.current = true;
        if (response.documents.length > 0) {
          const first = response.documents[0];
          const firstKey = getDocumentKey(first);
          setOpenTabs([first]);
          setActiveDocKey(firstKey);
          setActiveView("workspace");
        } else {
          setActiveView("home");
        }
      }
      return response.documents;
    } catch (error) {
      setDocsError(
        error instanceof Error ? error.message : "Could not load indexed documents.",
      );
      return [];
    } finally {
      setDocsLoading(false);
    }
  }, [checkCachedStatuses]);

  useEffect(() => {
    void refreshDocuments();
    void getHealth()
      .then((health) => {
        if (health.status !== "ok") setApiStatus("offline");
        else setApiStatus(health.generation_status === "available" ? "online" : "generation-offline");
      })
      .catch(() => setApiStatus("offline"));
  }, [refreshDocuments]);

  // Load cached PDF blob when activeDocument changes.
  useEffect(() => {
    let cancelled = false;
    if (!activeDocument) {
      setPdfBlob(null);
      return;
    }
    setPdfLoading(true);
    void (async () => {
      let blob = await getPdfFromCache(getCacheKeysForDocument(activeDocument));
      if (!blob && activeDocument.document_id) {
        try {
          blob = await getUploadedPdf(activeDocument.document_id);
          await savePdfToCache(getCacheKeysForDocument(activeDocument), blob);
          setCachedDocKeys((prev) => new Set(prev).add(getDocumentKey(activeDocument)));
        } catch {
          // Local PDFs indexed outside the upload API still need to be attached manually.
        }
      }
      if (!cancelled) {
        setPdfBlob(blob);
        setPdfLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeDocument]);

  const openDocumentInWorkspace = useCallback(
    (doc: IndexedDocument, page = 1) => {
      const key = getDocumentKey(doc);
      setOpenTabs((prev) =>
        prev.some((tab) => getDocumentKey(tab) === key) ? prev : [...prev, doc],
      );
      setActiveDocKey(key);
      setActiveView("workspace");
      setTargetPage(page);
      setPageJumpTick((n) => n + 1);
    },
    [],
  );

  const handleCloseTab = useCallback(
    (docKey: string) => {
      setOpenTabs((prev) => {
        const idx = prev.findIndex((tab) => getDocumentKey(tab) === docKey);
        const remaining = prev.filter((tab) => getDocumentKey(tab) !== docKey);
        if (activeDocKey === docKey) {
          if (remaining.length > 0) {
            const nextTab = remaining[Math.max(0, idx - 1)];
            setActiveDocKey(getDocumentKey(nextTab));
            setTargetPage(1);
          } else {
            setActiveDocKey(null);
            setActiveView("home");
          }
        }
        return remaining;
      });
    },
    [activeDocKey],
  );

  const runSingleUpload = useCallback(
    async (task: UploadTask) => {
      try {
        const result = await uploadPdfWithProgress(task.file, {
          onUploadProgress: (percent) => {
            setUploadTasks((prev) =>
              prev.map((item) =>
                item.id === task.id
                  ? { ...item, progress: percent, status: percent >= 100 ? "processing" : "uploading" }
                  : item,
              ),
            );
          },
          onProcessing: () => {
            setUploadTasks((prev) =>
              prev.map((item) =>
                item.id === task.id ? { ...item, progress: 100, status: "processing" } : item,
              ),
            );
          },
        });

        await savePdfToCache([result.source, result.filename], task.file);

        const latestDocs = await refreshDocuments();
        let matchedDoc =
          latestDocs.find((d) => d.source === result.source) ??
          latestDocs.find((d) => d.filename === result.filename);

        if (!matchedDoc) {
          let documentId: string | null = null;
          try {
            const digest = await crypto.subtle.digest("SHA-256", await task.file.arrayBuffer());
            documentId = Array.from(new Uint8Array(digest), (byte) =>
              byte.toString(16).padStart(2, "0"),
            ).join("");
          } catch {
            // The upload itself succeeded; a missing browser digest should not block opening Ask.
          }
          matchedDoc = {
            document_id: documentId,
            source: result.source,
            filename: result.filename,
            chunk_count: result.chunk_count,
            indexed_page_count: Math.max(0, result.page_count - result.empty_page_count),
          };
          setDocuments((prev) =>
            prev.some((doc) => doc.source === matchedDoc?.source)
              ? prev
              : [...prev, matchedDoc!],
          );
        }

        const docKey = getDocumentKey(matchedDoc);
        await savePdfToCache(getCacheKeysForDocument(matchedDoc), task.file);
        setCachedDocKeys((prev) => new Set(prev).add(docKey));
        openDocumentInWorkspace(matchedDoc, 1);
        setAssistantOpen(true);

        setUploadTasks((prev) =>
          prev.map((item) =>
            item.id === task.id
              ? { ...item, status: "completed", progress: 100, result }
              : item,
          ),
        );
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "The PDF could not be uploaded.";
        setUploadTasks((prev) =>
          prev.map((item) =>
            item.id === task.id ? { ...item, status: "failed", error: message } : item,
          ),
        );
      }
    },
    [openDocumentInWorkspace, refreshDocuments],
  );

  const handleStartUpload = useCallback(
    (files: File[]) => {
      const newTasks: UploadTask[] = files.map((file) => ({
        id: createUid(),
        file,
        filename: file.name,
        sizeBytes: file.size,
        progress: 0,
        status: "uploading",
      }));
      setUploadTasks((prev) => [...newTasks, ...prev]);
      for (const task of newTasks) {
        void runSingleUpload(task);
      }
    },
    [runSingleUpload],
  );

  const handleRetryTask = useCallback(
    (taskId: string) => {
      const existing = uploadTasks.find((t) => t.id === taskId);
      if (!existing) return;
      const resetTask: UploadTask = {
        ...existing,
        progress: 0,
        status: "uploading",
        error: undefined,
      };
      setUploadTasks((prev) => prev.map((t) => (t.id === taskId ? resetTask : t)));
      void runSingleUpload(resetTask);
    },
    [uploadTasks, runSingleUpload],
  );

  const handleDismissTask = useCallback((taskId: string) => {
    setUploadTasks((prev) => prev.filter((t) => t.id !== taskId));
  }, []);

  const handleAttachLocalPdf = useCallback(async (doc: IndexedDocument, file: File) => {
    const docKey = getDocumentKey(doc);
    await savePdfToCache(getCacheKeysForDocument(doc), file);
    setCachedDocKeys((prev) => new Set(prev).add(docKey));
    if (activeDocKey === docKey) {
      setPdfBlob(file);
    }
  }, [activeDocKey]);

  const handleCreateNewChat = useCallback(() => {
    const scope = activeDocument?.source ?? "";
    const newThread = makeEmptyThread(scope, "New conversation");
    setThreads((prev) => [newThread, ...prev]);
    setActiveThreadId(newThread.id);
    setAssistantOpen(true);
    if (activeDocument) {
      setActiveView("workspace");
    } else if (documents.length > 0) {
      openDocumentInWorkspace(documents[0], 1);
    } else {
      setActiveView("home");
    }
  }, [activeDocument, documents, openDocumentInWorkspace]);

  const handleSelectThread = useCallback(
    (threadId: string) => {
      setActiveThreadId(threadId);
      setAssistantOpen(true);
      const targetThread = threads.find((t) => t.id === threadId);
      if (targetThread?.sourceFilter) {
        const doc = documents.find((d) => d.source === targetThread.sourceFilter);
        if (doc) {
          openDocumentInWorkspace(doc, 1);
          return;
        }
      }
      if (activeDocument) {
        setActiveView("workspace");
      } else if (documents.length > 0) {
        openDocumentInWorkspace(documents[0], 1);
      }
    },
    [threads, documents, activeDocument, openDocumentInWorkspace],
  );

  const handleChangeThreadScope = useCallback(
    (sourceFilter: string) => {
      if (!activeThread) {
        const thread = makeEmptyThread(sourceFilter);
        setThreads((prev) => [thread, ...prev]);
        setActiveThreadId(thread.id);
        return;
      }
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThread.id
            ? { ...t, sourceFilter, updatedAt: new Date().toISOString() }
            : t,
        ),
      );
    },
    [activeThread],
  );

  const handleSendMessage = useCallback(
    async (question: string) => {
      if (chatBusy) return;

      let targetThread = activeThread;
      if (!targetThread) {
        targetThread = makeEmptyThread(activeDocument?.source ?? "");
        setThreads((prev) => [targetThread!, ...prev]);
        setActiveThreadId(targetThread.id);
      }

      const threadId = targetThread.id;
      const effectiveSource = targetThread.sourceFilter || undefined;
      const userMsg: ChatMessage = {
        id: createUid(),
        role: "user",
        content: question,
        timestamp: new Date().toISOString(),
      };

      const nextTitle =
        targetThread.messages.length === 0
          ? question.length > 48
            ? `${question.slice(0, 48).trim()}…`
            : question
          : targetThread.title;

      setThreads((prev) =>
        prev.map((t) =>
          t.id === threadId
            ? {
                ...t,
                title: nextTitle,
                updatedAt: new Date().toISOString(),
                messages: [...t.messages, userMsg],
              }
            : t,
        ),
      );

      setChatBusy(true);
      try {
        const result = await askQuestion({
          question,
          ...(effectiveSource ? { source: effectiveSource } : {}),
        });
        const assistantMsg: ChatMessage = {
          id: createUid(),
          role: "assistant",
          content: result.answer,
          timestamp: new Date().toISOString(),
          result,
        };
        setThreads((prev) =>
          prev.map((t) =>
            t.id === threadId
              ? {
                  ...t,
                  updatedAt: new Date().toISOString(),
                  messages: [...t.messages, assistantMsg],
                }
              : t,
          ),
        );
      } catch (error) {
        const errMessage =
          error instanceof Error ? error.message : "The question could not be answered.";
        const errorMsg: ChatMessage = {
          id: createUid(),
          role: "assistant",
          content: "",
          timestamp: new Date().toISOString(),
          error: errMessage,
        };
        setThreads((prev) =>
          prev.map((t) =>
            t.id === threadId
              ? {
                  ...t,
                  updatedAt: new Date().toISOString(),
                  messages: [...t.messages, errorMsg],
                }
              : t,
          ),
        );
      } finally {
        setChatBusy(false);
      }
    },
    [chatBusy, activeThread, activeDocument?.source],
  );

  const handleJumpToCitation = useCallback(
    (citation: Citation) => {
      const targetPageNum = citation.physical_page ?? 1;
      const matchedDoc =
        documents.find((doc) => citation.source && doc.source === citation.source) ??
        documents.find(
          (doc) => citation.source_filename && doc.filename === citation.source_filename,
        ) ??
        activeDocument;

      if (matchedDoc) {
        openDocumentInWorkspace(matchedDoc, targetPageNum);
      } else {
        setTargetPage(targetPageNum);
        setPageJumpTick((n) => n + 1);
      }
    },
    [documents, activeDocument, openDocumentInWorkspace],
  );

  const executeConfirmedAction = useCallback(async () => {
    if (!confirmState) return;
    const action = confirmState;
    setConfirmState(null);

    if (action.kind === "delete-thread") {
      setThreads((prev) => {
        const remaining = prev.filter((t) => t.id !== action.thread.id);
        if (activeThreadId === action.thread.id) {
          setActiveThreadId(remaining[0]?.id ?? null);
        }
        return remaining;
      });
    } else if (action.kind === "delete-document") {
      const docKey = getDocumentKey(action.doc);
      if (!action.doc.document_id) {
        setDocsError("This document has no stored identity and cannot be deleted safely.");
        return;
      }
      try {
        await deleteIndexedDocument(action.doc.document_id);
      } catch (error) {
        setDocsError(error instanceof Error ? error.message : "The document could not be deleted.");
        return;
      }
      await deletePdfFromCache(getCacheKeysForDocument(action.doc));
      setDocuments((prev) => prev.filter((doc) => getDocumentKey(doc) !== docKey));
      setOpenTabs((prev) => prev.filter((doc) => getDocumentKey(doc) !== docKey));
      if (activeDocKey === docKey) {
        setActiveDocKey(null);
        setPdfBlob(null);
        setActiveView("home");
      }
      setCachedDocKeys((prev) => {
        const next = new Set(prev);
        next.delete(docKey);
        return next;
      });
      if (activeDocKey === docKey) {
        setPdfBlob(null);
      }
    } else if (action.kind === "clear-all-cache") {
      await clearAllCachedPdfs();
      setCachedDocKeys(new Set());
      setPdfBlob(null);
    }
    }, [confirmState, activeThreadId, activeDocKey]);

  const confirmDialogConfig = useMemo(() => {
    if (!confirmState) return null;
    switch (confirmState.kind) {
      case "delete-thread":
        return {
          title: "Delete conversation?",
          description: `This permanently removes "${confirmState.thread.title}" from your local chat history.`,
          confirmLabel: "Delete chat",
          destructive: true,
        };
      case "delete-document":
        return {
          title: "Delete document?",
          description: `This removes "${confirmState.doc.filename ?? "this document"}" from the index and deletes its uploaded PDF from the server.`,
          confirmLabel: "Delete document",
          destructive: true,
        };
      case "clear-all-cache":
        return {
          title: "Clear all cached PDFs?",
          description:
            "This removes all locally cached PDF binaries from browser IndexedDB. Indexed documents in Qdrant are unaffected.",
          confirmLabel: "Clear cache",
          destructive: true,
        };
    }
  }, [confirmState]);

  return (
    <div className="app-shell">
      <a href="#main-workspace" className="skip-link">
        Skip to workspace
      </a>

      {/* Hidden quick upload/attach inputs for global triggers */}
      <input
        ref={hiddenUploadInputRef}
        type="file"
        accept="application/pdf,.pdf"
        multiple
        className="sr-only"
        onChange={(event) => {
          const files = event.target.files ? Array.from(event.target.files) : [];
          if (files.length > 0) {
            handleStartUpload(files);
            setActiveView("home");
          }
          event.target.value = "";
        }}
      />

      {sidebarOpenMobile && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpenMobile(false)}
          aria-hidden="true"
        />
      )}

      <Sidebar
        isOpen={sidebarOpenMobile}
        onCloseMobile={() => setSidebarOpenMobile(false)}
        activeView={activeView}
        onNavigateView={(view) => {
          if (view === "workspace" && !activeDocument && documents.length > 0) {
            openDocumentInWorkspace(documents[0], 1);
          } else {
            setActiveView(view);
          }
        }}
        sidebarTab={sidebarTab}
        onChangeSidebarTab={setSidebarTab}
        documents={documents}
        activeDocKey={activeDocKey}
        onSelectDocument={(doc) => openDocumentInWorkspace(doc, 1)}
        onRequestRemoveDocument={(doc) => setConfirmState({ kind: "delete-document", doc })}
        onTriggerUpload={() => setActiveView("home")}
        threads={threads}
        activeThreadId={activeThreadId}
        onSelectThread={handleSelectThread}
        onCreateNewChat={handleCreateNewChat}
        onRequestDeleteThread={(thread) => setConfirmState({ kind: "delete-thread", thread })}
        onOpenSettings={() => setInfoModal("settings")}
        onOpenSupport={() => setInfoModal("support")}
        apiStatus={apiStatus}
      />

      <main id="main-workspace" className="main-stage">
        {activeView !== "workspace" && (
          <div className="mobile-stage-header mobile-only">
            <button
              type="button"
              className="icon-btn"
              onClick={() => setSidebarOpenMobile(true)}
              aria-label="Open navigation sidebar"
            >
              <Menu size={18} />
            </button>
            <span className="mobile-stage-title">ज्ञानसेतु</span>
          </div>
        )}

        {activeView === "home" && (
          <WelcomeScreen
            documents={documents}
            tasks={uploadTasks}
            onStartUpload={handleStartUpload}
            onRetryTask={handleRetryTask}
            onDismissTask={handleDismissTask}
            onOpenDocument={(doc) => openDocumentInWorkspace(doc, 1)}
          />
        )}

        {activeView === "library" && (
          <DocumentLibrary
            documents={documents}
            loading={docsLoading}
            error={docsError}
            cachedDocKeys={cachedDocKeys}
            tasks={uploadTasks}
            onRefresh={() => void refreshDocuments()}
            onStartUpload={handleStartUpload}
            onRetryTask={handleRetryTask}
            onDismissTask={handleDismissTask}
            onOpenDocument={(doc) => openDocumentInWorkspace(doc, 1)}
            onAttachLocalPdf={(doc, file) => void handleAttachLocalPdf(doc, file)}
            onRequestRemoveDocument={(doc) => setConfirmState({ kind: "delete-document", doc })}
          />
        )}

        {activeView === "workspace" && (
          <div className={`three-panel-workspace ${assistantOpen ? "has-assistant" : "no-assistant"}`}>
            <DocumentViewer
              openTabs={openTabs}
              activeDocument={activeDocument}
              pdfBlob={pdfBlob}
              pdfLoading={pdfLoading}
              targetPage={targetPage}
              pageJumpTick={pageJumpTick}
              onPageChange={setTargetPage}
              onSelectTab={(doc) => openDocumentInWorkspace(doc, 1)}
              onCloseTab={handleCloseTab}
              onAddNewTab={() => setActiveView("home")}
              onAttachLocalPdf={(doc, file) => void handleAttachLocalPdf(doc, file)}
              assistantOpen={assistantOpen}
              onToggleAssistant={() => setAssistantOpen((prev) => !prev)}
              onOpenMobileSidebar={() => setSidebarOpenMobile(true)}
            />

            {assistantOpen && (
              <ChatWorkspace
                documents={documents}
                activeDocument={activeDocument}
                threads={threads}
                activeThread={activeThread}
                busy={chatBusy}
                onSelectThread={handleSelectThread}
                onCreateThread={handleCreateNewChat}
                onRequestDeleteThread={(thread) =>
                  setConfirmState({ kind: "delete-thread", thread })
                }
                onChangeThreadScope={handleChangeThreadScope}
                onSendMessage={(q) => void handleSendMessage(q)}
                onJumpToCitation={handleJumpToCitation}
                onTriggerUpload={() => hiddenUploadInputRef.current?.click()}
                onCloseAssistantMobile={() => setAssistantOpen(false)}
              />
            )}
          </div>
        )}
      </main>

      <ConfirmDialog
        open={confirmDialogConfig !== null}
        title={confirmDialogConfig?.title ?? ""}
        description={confirmDialogConfig?.description ?? ""}
        confirmLabel={confirmDialogConfig?.confirmLabel}
        destructive={confirmDialogConfig?.destructive}
        onConfirm={() => void executeConfirmedAction()}
        onCancel={() => setConfirmState(null)}
      />

      <InfoModal
        mode={infoModal}
        apiStatus={apiStatus}
        documentCount={documents.length}
        onClose={() => setInfoModal(null)}
        onRequestClearCache={() => setConfirmState({ kind: "clear-all-cache" })}
      />
    </div>
  );
}

export default App;
