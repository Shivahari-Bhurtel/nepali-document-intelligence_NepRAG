import { useMemo, useState } from "react";
import {
  CheckCircle2,
  ExternalLink,
  FileText,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import type { IndexedDocument } from "../types";
import { getDocumentKey } from "../types";

const NEPALI_DIGITS = "०१२३४५६७८९";

function toNepaliDigits(value: number): string {
  return String(value).replace(/[0-9]/g, (digit) => NEPALI_DIGITS[Number(digit)]);
}

interface DocumentLibraryProps {
  documents: IndexedDocument[];
  loading: boolean;
  error: string;
  cachedDocKeys: Set<string>;
  onRefresh: () => void;
  onOpenDocument: (doc: IndexedDocument) => void;
  onRequestRemoveDocument: (doc: IndexedDocument) => void;
}

export function DocumentLibrary({
  documents,
  loading,
  error,
  cachedDocKeys,
  onRefresh,
  onOpenDocument,
  onRequestRemoveDocument,
}: DocumentLibraryProps) {
  const [filter, setFilter] = useState("");

  const visibleDocuments = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (doc) =>
        (doc.filename ?? "").toLowerCase().includes(q) ||
        (doc.document_id ?? "").toLowerCase().includes(q),
    );
  }, [documents, filter]);

  return (
    <div className="library-view">
      <div className="library-container">
        <header className="library-page-header">
          <div>
            <h1 className="library-title">Library (लाइब्रेरी)</h1>
            <p className="library-subtitle">
              मुनामदन, चम्पा र शकुन्तला महाकाव्यको स्थानीय पुस्तक सङ्ग्रह।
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
                  ? "पुस्तक सङ्ग्रह उपलब्ध छैन। स्थानीय API र Qdrant जाँच गर्नुहोस्।"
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
                            <span className="status-pill attach">Open the book to load its preview</span>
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
