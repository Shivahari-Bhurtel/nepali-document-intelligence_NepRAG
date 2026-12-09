import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { API_BASE_URL } from "../api";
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
                <dd>ज्ञानसेतु · नेपाली पुस्तक RAG</dd>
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
            </dl>

            <div className="settings-cache-box">
              <div>
                <strong>Local browser PDF preview cache</strong>
                <p>
                  पुस्तकका PDF हरू preview का लागि ब्राउजर IndexedDB मा cache हुन्छन्। Chat
                  threads localStorage मा सुरक्षित हुन्छन्।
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
              <strong>ज्ञानसेतु</strong> मुनामदन, चम्पा र शकुन्तला महाकाव्यका पृष्ठहरू हेर्न र
              स्थानीय Nepali embeddings, Qdrant vector search तथा llama.cpp बाट citation-grounded
              प्रश्नोत्तर गर्न बनाइएको हो।
            </p>
            <ul className="support-list">
              <li>
                <strong>स्थानीय पुस्तक सङ्ग्रह:</strong> यी तीन पुस्तकहरू OCR र Nepali text
                preprocessing सहित पहिल्यै index गरिएका छन्।
              </li>
              <li>
                <strong>Page Citations:</strong> Click any numbered citation badge (for example{" "}
                <code>1</code>) or source chip below an AI answer to jump directly to that physical
                PDF page.
              </li>
              <li>
                <strong>पृष्ठ उद्धरण:</strong> उत्तरका citation मा क्लिक गर्दा सम्बन्धित पुस्तकको
                भौतिक PDF पृष्ठ खुल्छ।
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
