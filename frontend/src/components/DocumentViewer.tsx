import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
} from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  FileText,
  FolderUp,
  Loader2,
  Menu,
  Plus,
  X,
} from "lucide-react";
import { GlobalWorkerOptions, getDocument, type PDFDocumentProxy } from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import type { IndexedDocument } from "../types";
import { getDocumentKey } from "../types";
import { DocumentToolbar } from "./DocumentToolbar";

GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface PdfPageCanvasProps {
  pdfDoc: PDFDocumentProxy;
  pageNumber: number;
  scale: number;
  estimatedRatio: number;
  containerWidth: number;
  registerNode: (pageNumber: number, node: HTMLDivElement | null) => void;
}

function PdfPageCanvas({
  pdfDoc,
  pageNumber,
  scale,
  estimatedRatio,
  containerWidth,
  registerNode,
}: PdfPageCanvasProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [nearViewport, setNearViewport] = useState(pageNumber <= 3);
  const [dimensions, setDimensions] = useState<{ width: number; height: number }>(() => {
    const baseWidth = Math.max(320, Math.min(760, containerWidth > 0 ? containerWidth - 48 : 680));
    const width = Math.round(baseWidth * scale);
    return { width, height: Math.round(width * estimatedRatio) };
  });

  useEffect(() => {
    const node = wrapperRef.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setNearViewport(true);
          }
        }
      },
      { rootMargin: "700px 0px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!nearViewport) return;
    let cancelled = false;
    let renderTask: { cancel: () => void; promise: Promise<void> } | null = null;

    async function renderPage() {
      try {
        const page = await pdfDoc.getPage(pageNumber);
        if (cancelled) return;

        const baseViewport = page.getViewport({ scale: 1 });
        const viewport = page.getViewport({ scale });
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        setDimensions({
          width: Math.round(viewport.width),
          height: Math.round(viewport.height),
        });

        const canvas = canvasRef.current;
        if (!canvas) return;
        const context = canvas.getContext("2d");
        if (!context) return;

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        context.setTransform(dpr, 0, 0, dpr, 0, 0);
        // Keep baseViewport referenced cleanly for ratio clarity.
        void baseViewport;

        renderTask = page.render({ canvasContext: context, viewport, canvas });
        await renderTask.promise;
      } catch {
        // Ignore cancelled render errors when zooming or switching documents rapidly.
      }
    }

    void renderPage();
    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [pdfDoc, pageNumber, scale, nearViewport]);

  return (
    <div
      ref={(node) => {
        wrapperRef.current = node;
        registerNode(pageNumber, node);
      }}
      data-page-number={pageNumber}
      className="pdf-page-frame"
      style={{
        width: `${dimensions.width}px`,
        minHeight: `${dimensions.height}px`,
      }}
    >
      <canvas ref={canvasRef} className="pdf-page-canvas" />
      <div className="pdf-page-footer-badge">Page {pageNumber}</div>
    </div>
  );
}

interface DocumentViewerProps {
  openTabs: IndexedDocument[];
  activeDocument: IndexedDocument | null;
  pdfBlob: Blob | null;
  pdfLoading: boolean;
  targetPage: number;
  pageJumpTick?: number;
  onPageChange: (page: number) => void;
  onSelectTab: (doc: IndexedDocument) => void;
  onCloseTab: (docKey: string) => void;
  onAddNewTab: () => void;
  onAttachLocalPdf: (doc: IndexedDocument, file: File) => void;
  assistantOpen: boolean;
  onToggleAssistant: () => void;
  onOpenMobileSidebar: () => void;
}

export function DocumentViewer({
  openTabs,
  activeDocument,
  pdfBlob,
  pdfLoading,
  targetPage,
  pageJumpTick = 0,
  onPageChange,
  onSelectTab,
  onCloseTab,
  onAddNewTab,
  onAttachLocalPdf,
  assistantOpen,
  onToggleAssistant,
  onOpenMobileSidebar,
}: DocumentViewerProps) {
  const viewerRootRef = useRef<HTMLDivElement | null>(null);
  const scrollAreaRef = useRef<HTMLDivElement | null>(null);
  const pageNodesRef = useRef<Map<number, HTMLDivElement>>(new Map());
  const attachInputRef = useRef<HTMLInputElement | null>(null);
  const attachInputId = useId();

  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null);
  const [totalPages, setTotalPages] = useState(0);
  const [basePageSize, setBasePageSize] = useState<{ width: number; height: number }>({
    width: 612,
    height: 792,
  });
  const [parseError, setParseError] = useState("");
  const [fitWidth, setFitWidth] = useState(true);
  const [manualScale, setManualScale] = useState(1.0);
  const [containerWidth, setContainerWidth] = useState(760);
  const [showThumbnails, setShowThumbnails] = useState(false);
  const [showFindBar, setShowFindBar] = useState(false);
  const [findQuery, setFindQuery] = useState("");
  const [findMatches, setFindMatches] = useState<number[]>([]);
  const [findMatchIndex, setFindMatchIndex] = useState(0);
  const [findBusy, setFindBusy] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const activeDocKey = activeDocument ? getDocumentKey(activeDocument) : null;

  // Measure scroll viewport width so "Fit to width" stays responsive.
  useEffect(() => {
    const el = scrollAreaRef.current;
    if (!el) return;
    const updateWidth = () => setContainerWidth(el.clientWidth);
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(el);
    return () => observer.disconnect();
  }, [showThumbnails, assistantOpen]);

  // Listen to browser fullscreen state changes.
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  // Load PDF document via pdfjs-dist whenever pdfBlob changes.
  useEffect(() => {
    let cancelled = false;
    let loadingTask: ReturnType<typeof getDocument> | null = null;
    pageNodesRef.current.clear();
    setFindMatches([]);
    setFindMatchIndex(0);

    if (!pdfBlob) {
      setPdfDoc(null);
      setTotalPages(activeDocument?.indexed_page_count ?? 0);
      setParseError("");
      return;
    }

    setParseError("");
    async function load() {
      try {
        const bytes = await pdfBlob!.arrayBuffer();
        if (cancelled) return;
        const task = getDocument({ data: bytes });
        loadingTask = task;
        const proxy = await task.promise;
        if (cancelled) {
          void task.destroy();
          return;
        }
        const firstPage = await proxy.getPage(1);
        const vp = firstPage.getViewport({ scale: 1 });
        if (!cancelled) {
          setBasePageSize({ width: vp.width, height: vp.height });
          setPdfDoc(proxy);
          setTotalPages(proxy.numPages);
        }
      } catch {
        if (!cancelled) {
          setPdfDoc(null);
          setParseError("This PDF file could not be rendered by the browser PDF engine.");
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
      if (loadingTask) {
        void loadingTask.destroy();
      }
    };
  }, [pdfBlob, activeDocKey, activeDocument?.indexed_page_count]);

  const effectiveScale = fitWidth
    ? Math.max(0.5, Math.min(2.0, (containerWidth - 56) / Math.max(basePageSize.width, 1)))
    : manualScale;

  const estimatedRatio = basePageSize.height / Math.max(basePageSize.width, 1);

  const registerPageNode = useCallback((pageNumber: number, node: HTMLDivElement | null) => {
    if (node) {
      pageNodesRef.current.set(pageNumber, node);
    } else {
      pageNodesRef.current.delete(pageNumber);
    }
  }, []);

  // Scroll to targetPage when requested externally (citation click, toolbar input, thumbnail click).
  const lastProgrammaticPageRef = useRef<number>(1);
  const lastHandledJumpTickRef = useRef<number>(0);
  useEffect(() => {
    if (!pdfDoc || targetPage < 1 || targetPage > totalPages) return;
    const forcedJump = pageJumpTick !== lastHandledJumpTickRef.current;
    lastHandledJumpTickRef.current = pageJumpTick;
    if (!forcedJump && targetPage === lastProgrammaticPageRef.current) return;
    lastProgrammaticPageRef.current = targetPage;
    const node = pageNodesRef.current.get(targetPage);
    if (node) {
      node.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [targetPage, pageJumpTick, pdfDoc, totalPages]);

  // Track visible page as the user scrolls naturally.
  useEffect(() => {
    const root = scrollAreaRef.current;
    if (!root || !pdfDoc || totalPages === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        let bestPage: number | null = null;
        let bestRatio = 0;
        for (const entry of entries) {
          if (entry.isIntersecting && entry.intersectionRatio >= bestRatio) {
            const pageAttr = Number(entry.target.getAttribute("data-page-number"));
            if (!Number.isNaN(pageAttr)) {
              bestRatio = entry.intersectionRatio;
              bestPage = pageAttr;
            }
          }
        }
        if (bestPage !== null) {
          lastProgrammaticPageRef.current = bestPage;
          onPageChange(bestPage);
        }
      },
      { root, threshold: [0.2, 0.5, 0.8] },
    );

    for (const node of pageNodesRef.current.values()) {
      observer.observe(node);
    }
    return () => observer.disconnect();
  }, [pdfDoc, totalPages, onPageChange]);

  function handleJumpToPage(page: number) {
    const clamped = Math.max(1, Math.min(Math.max(totalPages, 1), page));
    lastProgrammaticPageRef.current = -1;
    onPageChange(clamped);
    const node = pageNodesRef.current.get(clamped);
    if (node) {
      lastProgrammaticPageRef.current = clamped;
      node.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  async function runTextSearch(query: string) {
    const trimmed = query.trim().toLowerCase();
    if (!trimmed || !pdfDoc) {
      setFindMatches([]);
      setFindMatchIndex(0);
      return;
    }
    setFindBusy(true);
    try {
      const matchedPages: number[] = [];
      for (let i = 1; i <= pdfDoc.numPages; i++) {
        const page = await pdfDoc.getPage(i);
        const content = await page.getTextContent();
        const text = content.items
          .map((item) => ("str" in item ? item.str : ""))
          .join(" ")
          .toLowerCase();
        if (text.includes(trimmed)) {
          matchedPages.push(i);
        }
      }
      setFindMatches(matchedPages);
      setFindMatchIndex(0);
      if (matchedPages.length > 0) {
        handleJumpToPage(matchedPages[0]);
      }
    } finally {
      setFindBusy(false);
    }
  }

  function stepFindMatch(delta: number) {
    if (findMatches.length === 0) return;
    const nextIdx = (findMatchIndex + delta + findMatches.length) % findMatches.length;
    setFindMatchIndex(nextIdx);
    handleJumpToPage(findMatches[nextIdx]);
  }

  function handleAttachChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file && activeDocument) {
      onAttachLocalPdf(activeDocument, file);
    }
    event.target.value = "";
  }

  function handleDownloadPdf() {
    if (!pdfBlob || !activeDocument) return;
    const url = URL.createObjectURL(pdfBlob);
    const a = document.createElement("a");
    a.href = url;
    a.download = activeDocument.filename ?? "document.pdf";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function toggleFullscreen() {
    const el = viewerRootRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else if (el.requestFullscreen) {
      await el.requestFullscreen();
    }
  }

  return (
    <section
      ref={viewerRootRef}
      className="viewer-pane"
      aria-label="Document viewer"
    >
      <input
        ref={attachInputRef}
        id={attachInputId}
        type="file"
        accept="application/pdf,.pdf"
        className="sr-only"
        onChange={handleAttachChange}
      />

      {/* Top Document Tabs Bar (mirrors reference image) */}
      <div className="viewer-top-bar">
        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onOpenMobileSidebar}
          aria-label="Open navigation sidebar"
        >
          <Menu size={16} />
        </button>

        <div className="doc-tabs-strip" role="tablist" aria-label="Open documents">
          {openTabs.map((tab) => {
            const key = getDocumentKey(tab);
            const isSelected = key === activeDocKey;
            return (
              <div
                key={key}
                className={`doc-tab ${isSelected ? "is-active" : ""}`}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  className="doc-tab-trigger"
                  onClick={() => onSelectTab(tab)}
                  title={tab.filename ?? "Untitled document"}
                >
                  <FileText size={13} strokeWidth={1.75} aria-hidden="true" />
                  <span className="doc-tab-title">
                    {tab.filename ?? "Untitled document"}
                  </span>
                </button>
                <button
                  type="button"
                  className="doc-tab-close"
                  onClick={() => onCloseTab(key)}
                  aria-label={`Close ${tab.filename ?? "document"}`}
                >
                  <X size={12} />
                </button>
              </div>
            );
          })}

          <button
            type="button"
            className="doc-tab-add"
            onClick={onAddNewTab}
            aria-label="Upload or add document"
            title="Upload PDF"
          >
            <Plus size={14} strokeWidth={1.75} />
          </button>
        </div>

      </div>

      <DocumentToolbar
        hasPdf={Boolean(pdfDoc)}
        currentPage={targetPage}
        totalPages={totalPages}
        zoomScale={effectiveScale}
        fitWidth={fitWidth}
        showThumbnails={showThumbnails}
        showFindBar={showFindBar}
        isFullscreen={isFullscreen}
        assistantOpen={assistantOpen}
        onToggleThumbnails={() => setShowThumbnails((prev) => !prev)}
        onToggleFindBar={() => setShowFindBar((prev) => !prev)}
        onZoomIn={() => {
          setFitWidth(false);
          setManualScale((prev) => Math.min(2.5, Number((prev + 0.15).toFixed(2))));
        }}
        onZoomOut={() => {
          setFitWidth(false);
          setManualScale((prev) => Math.max(0.4, Number((prev - 0.15).toFixed(2))));
        }}
        onSelectZoomPreset={(preset) => {
          if (preset === "fit") {
            setFitWidth(true);
          } else {
            setFitWidth(false);
            setManualScale(preset);
          }
        }}
        onGoToPage={handleJumpToPage}
        onToggleFullscreen={() => void toggleFullscreen()}
        onToggleAssistant={onToggleAssistant}
        onAttachLocalPdf={() => attachInputRef.current?.click()}
        onDownloadPdf={pdfBlob ? handleDownloadPdf : undefined}
      />

      {showFindBar && pdfDoc && (
        <div className="pdf-find-bar" role="search" aria-label="Find in PDF">
          <input
            type="search"
            value={findQuery}
            onChange={(event) => setFindQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void runTextSearch(findQuery);
              }
            }}
            placeholder="Find text in PDF pages…"
            aria-label="Search text inside PDF"
          />
          <button
            type="button"
            className="btn-secondary btn-xs"
            onClick={() => void runTextSearch(findQuery)}
            disabled={findBusy || !findQuery.trim()}
          >
            {findBusy ? "Searching…" : "Find"}
          </button>
          {findMatches.length > 0 && (
            <span className="find-match-count">
              {findMatchIndex + 1} / {findMatches.length} pages (p.{findMatches[findMatchIndex]})
            </span>
          )}
          <button
            type="button"
            className="icon-btn-xs"
            disabled={findMatches.length === 0}
            onClick={() => stepFindMatch(-1)}
            aria-label="Previous matching page"
          >
            <ChevronUp size={14} />
          </button>
          <button
            type="button"
            className="icon-btn-xs"
            disabled={findMatches.length === 0}
            onClick={() => stepFindMatch(1)}
            aria-label="Next matching page"
          >
            <ChevronDown size={14} />
          </button>
          <button
            type="button"
            className="icon-btn-xs"
            onClick={() => setShowFindBar(false)}
            aria-label="Close find bar"
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className="viewer-body">
        {showThumbnails && pdfDoc && (
          <nav className="pdf-thumbnails-rail" aria-label="Document pages">
            {Array.from({ length: totalPages }, (_, index) => index + 1).map((pageNum) => (
              <button
                key={pageNum}
                type="button"
                className={`thumbnail-page-btn ${targetPage === pageNum ? "is-active" : ""}`}
                onClick={() => handleJumpToPage(pageNum)}
              >
                <span className="thumbnail-box">Page {pageNum}</span>
              </button>
            ))}
          </nav>
        )}

        <div ref={scrollAreaRef} className="pdf-scroll-area">
          {!activeDocument ? (
            <div className="viewer-placeholder">
              <FileText size={28} strokeWidth={1.5} className="muted-icon" aria-hidden="true" />
              <h2>No document selected</h2>
              <p>Select an indexed document from the sidebar or upload a new PDF.</p>
            </div>
          ) : pdfLoading ? (
            <div className="viewer-placeholder" role="status">
              <Loader2 size={22} className="spin-icon" aria-hidden="true" />
              <p>Loading PDF document…</p>
            </div>
          ) : parseError ? (
            <div className="viewer-placeholder">
              <AlertCircle size={24} className="muted-icon" aria-hidden="true" />
              <h2>Unable to render PDF</h2>
              <p>{parseError}</p>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => attachInputRef.current?.click()}
              >
                <FolderUp size={14} aria-hidden="true" />
                Load another PDF copy
              </button>
            </div>
          ) : !pdfDoc ? (
            <div className="viewer-placeholder preview-missing">
              <FileText size={28} strokeWidth={1.5} className="muted-icon" aria-hidden="true" />
              <h2>{activeDocument.filename ?? "Indexed document"}</h2>
              <p className="viewer-missing-desc">
                This document is indexed in ज्ञानसेतु ({activeDocument.indexed_page_count} pages ·{" "}
                {activeDocument.chunk_count} chunks) and ready for AI Q&amp;A in the Ask tab.
              </p>
              <p className="viewer-missing-note">
                Preview is unavailable for this indexed document. Load a local PDF copy to read it
                here.
              </p>
              <div className="viewer-missing-actions">
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => attachInputRef.current?.click()}
                >
                  <FolderUp size={14} aria-hidden="true" />
                  Load local PDF for preview
                </button>
                {!assistantOpen && (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={onToggleAssistant}
                  >
                    Ask AI about this document
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="pdf-pages-stack">
              {Array.from({ length: totalPages }, (_, idx) => idx + 1).map((pageNum) => (
                <PdfPageCanvas
                  key={`${activeDocKey}-${pageNum}`}
                  pdfDoc={pdfDoc}
                  pageNumber={pageNum}
                  scale={effectiveScale}
                  estimatedRatio={estimatedRatio}
                  containerWidth={containerWidth}
                  registerNode={registerPageNode}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
