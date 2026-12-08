import { useId, useMemo, useRef, useState, type ChangeEvent } from "react";
import {
  CheckCircle2,
  ExternalLink,
  FileText,
  FolderUp,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import type { IndexedDocument, UploadTask } from "../types";
import { getDocumentKey } from "../types";
import { DocumentUpload } from "./DocumentUpload";

const NEPALI_DIGITS = "०१२३४५६७८९";

function toNepaliDigits(value: number): string {
  return String(value).replace(/[0-9]/g, (digit) => NEPALI_DIGITS[Number(digit)]);
}

interface DocumentLibraryProps {
  documents: IndexedDocument[];
  loading: boolean;
  error: string;
  cachedDocKeys: Set<string>;
  tasks: UploadTask[];
  onRefresh: () => void;
  onStartUpload: (files: File[]) => void;
  onRetryTask: (taskId: string) => void;
  onDismissTask: (taskId: string) => void;
  onOpenDocument: (doc: IndexedDocument) => void;
  onAttachLocalPdf: (doc: IndexedDocument, file: File) => void;
  onRequestRemoveDocument: (doc: IndexedDocument) => void;
}

export function DocumentLibrary({
  documents,
  loading,
  error,
  cachedDocKeys,
  tasks,
  onRefresh,
  onStartUpload,
  onRetryTask,
  onDismissTask,
  onOpenDocument,
  onAttachLocalPdf,
  onRequestRemoveDocument,
}: DocumentLibraryProps) {
  const [filter, setFilter] = useState("");
  const attachInputId = useId();
  const attachRef = useRef<HTMLInputElement | null>(null);
  const targetDocRef = useRef<IndexedDocument | null>(null);

  const visibleDocuments = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (doc) =>
        (doc.filename ?? "").toLowerCase().includes(q) ||
        (doc.document_id ?? "").toLowerCase().includes(q),
    );
  }, [documents, filter]);

  function triggerAttach(doc: IndexedDocument) {
    targetDocRef.current = doc;
    attachRef.current?.click();
  }

  function handleAttachFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    const doc = targetDocRef.current;
    if (file && doc) {
      onAttachLocalPdf(doc, file);
    }
    targetDocRef.current = null;
    event.target.value = "";
  }

  return (
    <div className="library-view">
      <input
        ref={attachRef}
        id={attachInputId}
        type="file"
        accept="application/pdf,.pdf"
        className="sr-only"
        onChange={handleAttachFile}
      />

      <div className="library-container">
        <header className="library-page-header">
          <div>
            <h1 className="library-title">Library (लाइब्रेरी)</h1>
            <p className="library-subtitle">
              Manage indexed Nepali and English PDFs in your ज्ञानसेतु library.
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={onRefresh}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? "spin-icon" : undefined} aria-hidden="true" />
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </header>

        <DocumentUpload
          documents={documents}
          tasks={tasks}
          onStartUpload={onStartUpload}
          onRetryTask={onRetryTask}
          onDismissTask={onDismissTask}
          compact
        />

        {error && (
          <div className="inline-notice error" role="alert">
            <span>{error}</span>
          </div>
        )}

        <div className="library-table-panel">
          <div className="library-table-toolbar">
            <span className="library-count">
              {visibleDocuments.length} {visibleDocuments.length === 1 ? "document" : "documents"} (
              {toNepaliDigits(visibleDocuments.length)} {visibleDocuments.length === 1 ? "कागजात" : "कागजातहरू"})
            </span>
            <div className="library-search">
              <Search size={14} className="muted-icon" aria-hidden="true" />
              <input
                type="search"
                value={filter}
                onChange={(event) => setFilter(event.target.value)}
                placeholder="Search by filename or ID…"
                aria-label="Filter library documents"
              />
            </div>
          </div>

          {visibleDocuments.length === 0 ? (
            <div className="library-empty">
              <FileText size={24} strokeWidth={1.5} className="muted-icon" aria-hidden="true" />
              <p>
                {documents.length === 0
                  ? "No documents indexed yet. Upload a PDF above to begin."
                  : "No documents match your filter."}
              </p>
            </div>
          ) : (
            <div className="library-table-scroll">
              <table className="library-table">
                <thead>
                  <tr>
                    <th scope="col">Document (कागजात)</th>
                    <th scope="col">Pages (पृष्ठहरू)</th>
                    <th scope="col">Chunks (खण्डहरू)</th>
                    <th scope="col">Viewer source (पूर्वावलोकन स्रोत)</th>
                    <th scope="col">Actions (कार्यहरू)</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleDocuments.map((doc) => {
                    const key = getDocumentKey(doc);
                    const hasPreview = cachedDocKeys.has(key);
                    return (
                      <tr key={key}>
                        <td>
                          <div className="table-doc-cell">
                            <FileText size={15} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
                            <div className="table-doc-text">
                              <button
                                type="button"
                                className="table-doc-link"
                                onClick={() => onOpenDocument(doc)}
                              >
                                {doc.filename ?? "Untitled document"}
                              </button>
                              {doc.document_id && (
                                <span className="table-doc-id">{doc.document_id.slice(0, 12)}</span>
                              )}
                            </div>
                          </div>
                        </td>
                        <td>{doc.indexed_page_count}</td>
                        <td>{doc.chunk_count}</td>
                        <td>
                          {hasPreview ? (
                            <span className="status-pill ready">
                              <CheckCircle2 size={12} aria-hidden="true" />
                              PDF ready
                            </span>
                          ) : (
                            <button
                              type="button"
                              className="status-pill attach"
                              onClick={() => triggerAttach(doc)}
                              title="Backend does not expose raw PDF downloads; load local PDF for visual rendering"
                            >
                              <FolderUp size={12} aria-hidden="true" />
                              Load PDF
                            </button>
                          )}
                        </td>
                        <td>
                          <div className="table-actions">
                            <button
                              type="button"
                              className="btn-secondary btn-xs"
                              onClick={() => onOpenDocument(doc)}
                            >
                              <ExternalLink size={12} aria-hidden="true" />
                              Open
                            </button>
                            <button
                              type="button"
                              className="icon-btn-xs"
                              onClick={() => onRequestRemoveDocument(doc)}
                              aria-label={`Delete ${doc.filename ?? "document"}`}
                              title="Delete document and indexed chunks"
                            >
                              <Trash2 size={13} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
