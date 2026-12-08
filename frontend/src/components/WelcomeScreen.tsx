import { ArrowRight, FileText } from "lucide-react";
import type { IndexedDocument, UploadTask } from "../types";
import { DocumentUpload } from "./DocumentUpload";

interface WelcomeScreenProps {
  documents: IndexedDocument[];
  tasks: UploadTask[];
  onStartUpload: (files: File[]) => void;
  onRetryTask: (taskId: string) => void;
  onDismissTask: (taskId: string) => void;
  onOpenDocument: (doc: IndexedDocument) => void;
}

export function WelcomeScreen({
  documents,
  tasks,
  onStartUpload,
  onRetryTask,
  onDismissTask,
  onOpenDocument,
}: WelcomeScreenProps) {
  return (
    <div className="welcome-workspace">
      <div className="welcome-inner">
        <header className="welcome-header">
          <h1 className="welcome-title">
            कागजात अपलोड गर्नुहोस् र AI सँग ज्ञान अन्वेषण गर्नुहोस्।
          </h1>
        </header>

        <DocumentUpload
          documents={documents}
          tasks={tasks}
          onStartUpload={onStartUpload}
          onRetryTask={onRetryTask}
          onDismissTask={onDismissTask}
        />

        {documents.length > 0 && (
          <section className="welcome-recent" aria-label="Indexed documents">
            <div className="welcome-recent-header">
              <span>Indexed in workspace ({documents.length})</span>
            </div>
            <div className="welcome-recent-list">
              {documents.slice(0, 4).map((doc) => (
                <button
                  key={doc.document_id ?? doc.source ?? doc.filename}
                  type="button"
                  className="welcome-recent-item"
                  onClick={() => onOpenDocument(doc)}
                >
                  <FileText size={15} strokeWidth={1.75} aria-hidden="true" />
                  <span className="welcome-recent-name">
                    {doc.filename ?? "Untitled document"}
                  </span>
                  <span className="welcome-recent-meta">
                    {doc.indexed_page_count}p · {doc.chunk_count} chunks
                  </span>
                  <ArrowRight size={14} className="welcome-recent-arrow" aria-hidden="true" />
                </button>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
