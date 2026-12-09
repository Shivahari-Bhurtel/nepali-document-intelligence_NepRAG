import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { API_BASE_URL, MAX_UPLOAD_BYTES } from "../api";
import type { ApiStatus } from "../types";

interface InfoModalProps {
  mode: "settings" | "support" | null;
  apiStatus: ApiStatus;
  documentCount: number;
  onClose: () => void;
  onRequestClearCache: () => void;
}

export function InfoModal({
  mode,
  apiStatus,
  documentCount,
  onClose,
  onRequestClearCache,
}: InfoModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (mode !== null && !dialog.open) {
      dialog.returnValue = "";
      dialog.showModal();
    } else if (mode === null && dialog.open) {
      dialog.close();
    }
  }, [mode]);

  const title = mode === "settings" ? "Workspace Settings" : "Support & Guide";

  return (
    <dialog
      ref={dialogRef}
      className="neprag-dialog info-dialog"
      aria-labelledby="info-modal-title"
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = "";
        onClose();
      }}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="dialog-surface">
        <div className="info-modal-header">
          <h1 id="info-modal-title" className="dialog-title">
            {title}
          </h1>
          <button
            type="button"
            className="icon-btn-xs"
            onClick={onClose}
            aria-label="Close modal"
            autoFocus
          >
            <X size={16} />
          </button>
        </div>

        {mode === "settings" && (
          <div className="info-modal-body">
            <dl className="details-grid">
              <div className="detail-row">
                <dt>Application</dt>
                <dd>ज्ञानसेतु · Nepali &amp; English Academic RAG</dd>
              </div>
              <div className="detail-row">
                <dt>Backend API URL</dt>
                <dd className="detail-mono detail-break">{API_BASE_URL}</dd>
              </div>
              <div className="detail-row">
                <dt>Service status</dt>
                <dd>
                  <span className="inline-status-text">
                    <span className={`status-dot status-${apiStatus}`} aria-hidden="true" />
                    {apiStatus === "online"
                      ? "API and llama.cpp available"
                      : apiStatus === "generation-offline"
                        ? "API connected · llama.cpp unavailable"
                        : apiStatus === "checking"
                          ? "Checking connection…"
                          : "Backend API unreachable"}
                  </span>
                </dd>
              </div>
              <div className="detail-row">
                <dt>Indexed documents</dt>
                <dd>{documentCount}</dd>
              </div>
              <div className="detail-row">
                <dt>Upload limit</dt>
                <dd>{Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB per PDF</dd>
              </div>
            </dl>

            <div className="settings-cache-box">
              <div>
                <strong>Local browser PDF preview cache</strong>
                <p>
                  Uploaded PDFs are cached locally in IndexedDB so they render in the document
                  viewer across reloads. Chat threads are stored in localStorage.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary btn-xs"
                onClick={() => {
                  onClose();
                  onRequestClearCache();
                }}
              >
                Clear PDF cache
              </button>
            </div>
          </div>
        )}

        {mode === "support" && (
          <div className="info-modal-body support-copy">
            <p>
              <strong>ज्ञानसेतु</strong> lets you upload Nepali and English academic PDFs, inspect
                pages inline, and ask citation-grounded questions powered by local Nepali embeddings,
                Qdrant vector search, and llama.cpp generation.
            </p>
            <ul className="support-list">
              <li>
                <strong>Upload &amp; OCR:</strong> Scanned Nepali PDFs are processed with PyMuPDF
                and Tesseract OCR (<code>nep+eng</code>) during upload. Large scanned books may take
                several minutes to index.
              </li>
              <li>
                <strong>Page Citations:</strong> Click any numbered citation badge (for example{" "}
                <code>1</code>) or source chip below an AI answer to jump directly to that physical
                PDF page.
              </li>
              <li>
                <strong>Pre-indexed PDFs:</strong> Documents indexed outside this browser session
                still work for AI Q&amp;A immediately; use <em>Load local PDF for preview</em> in
                the viewer to render their pages inline.
              </li>
            </ul>
          </div>
        )}

        <div className="dialog-actions">
          <button type="button" className="btn-primary" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </dialog>
  );
}
