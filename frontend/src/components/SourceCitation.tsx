import { Fragment } from "react";
import { AlertTriangle, FileText } from "lucide-react";
import type { Citation } from "../types";
import { getBookDisplayTitle } from "../types";

interface SourceCitationProps {
  citations: Citation[];
  sourceReferences: Citation[];
  onJumpToCitation: (citation: Citation) => void;
}

export function AnswerTextWithCitations({
  answer,
  citations,
  sourceReferences = [],
  onJumpToCitation,
}: {
  answer: string;
  citations: Citation[];
  sourceReferences?: Citation[];
  onJumpToCitation: (citation: Citation) => void;
}) {
  const citationMap = new Map<number, Citation>();
  for (const c of sourceReferences) {
    citationMap.set(c.reference_id, c);
  }
  for (const c of citations) {
    citationMap.set(c.reference_id, c);
  }

  const parts = answer.split(/(\[\s*\d+(?:\s*,\s*\d+)*\s*\])/g);

  return (
    <div className="answer-prose">
      {parts.map((part, index) => {
        const match = /^\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]$/.exec(part);
        if (!match) {
          return <Fragment key={index}>{part}</Fragment>;
        }
        const ids = match[1]
          .split(",")
          .map((token) => Number.parseInt(token.trim(), 10))
          .filter((id) => !Number.isNaN(id));

        return (
          <Fragment key={index}>
            {ids.map((refId, idIdx) => {
              const target = citationMap.get(refId);
              if (!target) {
                return (
                  <span key={`${index}-${idIdx}`} className="inline-citation-badge is-static">
                    {refId}
                  </span>
                );
              }
              const titleParts = [
                target.source_filename ?? "Document",
                target.physical_page !== null ? `Page ${target.physical_page}` : null,
                target.printed_page ? `Folio ${target.printed_page}` : null,
              ].filter(Boolean);
              return (
                <button
                  key={`${index}-${idIdx}`}
                  type="button"
                  className="inline-citation-badge"
                  onClick={() => onJumpToCitation(target)}
                  title={`Jump to ${titleParts.join(" · ")}`}
                >
                  {refId}
                </button>
              );
            })}
          </Fragment>
        );
      })}
    </div>
  );
}

export function SourceCitation({
  citations,
  sourceReferences,
  onJumpToCitation,
}: SourceCitationProps) {
  const items = citations.length > 0 ? citations : sourceReferences;
  const showingFallbackRefs = citations.length === 0 && sourceReferences.length > 0;

  if (items.length === 0) {
    return (
      <p className="citations-empty">
        यस उत्तरका लागि स्रोत उल्लेख उपलब्ध छैन।
      </p>
    );
  }

  return (
    <div className="citations-block">
      <div className="citations-heading">
        {showingFallbackRefs ? "प्राप्त सन्दर्भहरू" : "स्रोतहरू"}
      </div>
      <div className="citations-list" aria-label="Answer source citations">
        {items.map((citation) => {
          const canJump = citation.physical_page !== null;
          const bookTitle = getBookDisplayTitle(citation.source_filename);
          return (
            <button
              key={`${citation.reference_id}-${citation.source ?? "unknown"}-${citation.chunk_index ?? "x"}`}
              type="button"
              className={`citation-chip ${canJump ? "is-clickable" : ""}`}
              onClick={() => {
                if (canJump || citation.source) {
                  onJumpToCitation(citation);
                }
              }}
              title={
                citation.physical_page !== null
                  ? `Open ${bookTitle} (${citation.source_filename ?? "document"}) at page ${citation.physical_page}`
                  : bookTitle
              }
            >
              <span className="citation-chip-num">{citation.reference_id}</span>
              <FileText size={12} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
              <span className="citation-chip-body">
                <span className="citation-chip-name">
                  {bookTitle}
                </span>
                <span className="citation-chip-meta">
                  {citation.physical_page !== null && `पृ. ${citation.physical_page.toLocaleString("ne-NP")}`}
                  {citation.printed_page && ` · फोलियो ${citation.printed_page}`}
                  {citation.score !== null && ` · ${(citation.score * 100).toFixed(0)}%`}
                </span>
              </span>
              {citation.review_required && (
                <span
                  className="citation-review-flag"
                  title="OCR or mixed-script text flagged for review; verify against PDF page"
                >
                  <AlertTriangle size={11} aria-hidden="true" />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
