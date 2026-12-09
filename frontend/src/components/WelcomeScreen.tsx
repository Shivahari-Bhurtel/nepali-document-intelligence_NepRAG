import { ArrowRight, BookOpen, FileText } from "lucide-react";
import type { IndexedDocument } from "../types";

interface WelcomeScreenProps {
  documents: IndexedDocument[];
  onOpenDocument: (doc: IndexedDocument) => void;
}

export function WelcomeScreen({ documents, onOpenDocument }: WelcomeScreenProps) {
  return (
    <div className="welcome-workspace">
      <div className="welcome-inner">
        <header className="welcome-header">
          <BookOpen size={28} aria-hidden="true" />
          <h1 className="welcome-title">तीन नेपाली पुस्तकहरूसँग प्रश्नोत्तर</h1>
          <p>मुनामदन, चम्पा र शकुन्तला महाकाव्यका पाठमा आधारित उत्तर खोज्नुहोस्।</p>
        </header>
        <section className="welcome-recent" aria-label="Nepali book collection">
          <div className="welcome-recent-header">
            <span>पुस्तक सङ्ग्रह ({documents.length})</span>
          </div>
          <div className="welcome-recent-list">
            {documents.map((doc) => (
              <button
                key={doc.document_id ?? doc.source ?? doc.filename}
                type="button"
                className="welcome-recent-item"
                onClick={() => onOpenDocument(doc)}
              >
                <FileText size={15} strokeWidth={1.75} aria-hidden="true" />
                <span className="welcome-recent-name">{doc.filename ?? "पुस्तक"}</span>
                <span className="welcome-recent-meta">
                  {doc.indexed_page_count} पृष्ठ · {doc.chunk_count} अंश
                </span>
                <ArrowRight size={14} className="welcome-recent-arrow" aria-hidden="true" />
              </button>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
