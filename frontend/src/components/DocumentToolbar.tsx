import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Download,
  FolderUp,
  LayoutGrid,
  Maximize2,
  Minimize2,
  MoreVertical,
  PanelRight,
  Search,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

interface DocumentToolbarProps {
  hasPdf: boolean;
  currentPage: number;
  totalPages: number;
  zoomScale: number;
  fitWidth: boolean;
  showThumbnails: boolean;
  showFindBar: boolean;
  isFullscreen: boolean;
  assistantOpen: boolean;
  onToggleThumbnails: () => void;
  onToggleFindBar: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onSelectZoomPreset: (preset: number | "fit") => void;
  onGoToPage: (page: number) => void;
  onToggleFullscreen: () => void;
  onToggleAssistant: () => void;
  onAttachLocalPdf: () => void;
  onDownloadPdf?: () => void;
}

const ZOOM_PRESETS = [0.5, 0.75, 0.81, 1.0, 1.25, 1.5, 2.0];

export function DocumentToolbar({
  hasPdf,
  currentPage,
  totalPages,
  zoomScale,
  fitWidth,
  showThumbnails,
  showFindBar,
  isFullscreen,
  assistantOpen,
  onToggleThumbnails,
  onToggleFindBar,
  onZoomIn,
  onZoomOut,
  onSelectZoomPreset,
  onGoToPage,
  onToggleFullscreen,
  onToggleAssistant,
  onAttachLocalPdf,
  onDownloadPdf,
}: DocumentToolbarProps) {
  const [pageInput, setPageInput] = useState(String(currentPage));
  const [zoomMenuOpen, setZoomMenuOpen] = useState(false);
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const zoomWrapRef = useRef<HTMLDivElement | null>(null);
  const moreWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setPageInput(String(currentPage));
  }, [currentPage]);

  useEffect(() => {
    function handleOutsideClick(event: MouseEvent) {
      const target = event.target as Node;
      if (zoomWrapRef.current && !zoomWrapRef.current.contains(target)) {
        setZoomMenuOpen(false);
      }
      if (moreWrapRef.current && !moreWrapRef.current.contains(target)) {
        setMoreMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  function commitPageInput(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!hasPdf || totalPages < 1) return;
    const parsed = Number.parseInt(pageInput, 10);
    if (!Number.isNaN(parsed)) {
      const clamped = Math.max(1, Math.min(totalPages, parsed));
      onGoToPage(clamped);
      setPageInput(String(clamped));
    } else {
      setPageInput(String(currentPage));
    }
  }

  const displayPercent = Math.round(zoomScale * 100);

  return (
    <div
      className="doc-toolbar"
      role="toolbar"
      aria-label="Document viewer controls"
    >
      <div className="toolbar-group" role="group" aria-label="View and zoom">
        <button
          type="button"
          className="toolbar-icon-btn"
          aria-pressed={showThumbnails}
          aria-label="Toggle page thumbnails"
          title="Page thumbnails"
          disabled={!hasPdf}
          onClick={onToggleThumbnails}
        >
          <LayoutGrid size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-pressed={showFindBar}
          aria-label="Search inside document"
          title="Search in PDF"
          disabled={!hasPdf}
          onClick={onToggleFindBar}
        >
          <Search size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-label="Zoom out"
          title="Zoom out"
          disabled={!hasPdf || zoomScale <= 0.4}
          onClick={onZoomOut}
        >
          <ZoomOut size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>

        <div className="toolbar-menu-wrap" ref={zoomWrapRef}>
          <button
            type="button"
            className="toolbar-zoom-btn"
            aria-haspopup="menu"
            aria-expanded={zoomMenuOpen}
            disabled={!hasPdf}
            onClick={() => setZoomMenuOpen((prev) => !prev)}
            title="Zoom level"
          >
            <span>{fitWidth ? `${displayPercent}%` : `${displayPercent}%`}</span>
            <ChevronDown size={12} strokeWidth={1.75} aria-hidden="true" />
          </button>

          {zoomMenuOpen && (
            <div className="toolbar-dropdown" role="menu" aria-label="Zoom presets">
              <button
                type="button"
                role="menuitemradio"
                aria-checked={fitWidth}
                className={`dropdown-item ${fitWidth ? "is-selected" : ""}`}
                onClick={() => {
                  onSelectZoomPreset("fit");
                  setZoomMenuOpen(false);
                }}
              >
                Fit to width
              </button>
              <div className="dropdown-divider" role="separator" />
              {ZOOM_PRESETS.map((preset) => {
                const isSelected = !fitWidth && Math.abs(zoomScale - preset) < 0.02;
                return (
                  <button
                    key={preset}
                    type="button"
                    role="menuitemradio"
                    aria-checked={isSelected}
                    className={`dropdown-item ${isSelected ? "is-selected" : ""}`}
                    onClick={() => {
                      onSelectZoomPreset(preset);
                      setZoomMenuOpen(false);
                    }}
                  >
                    {Math.round(preset * 100)}%
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-label="Zoom in"
          title="Zoom in"
          disabled={!hasPdf || zoomScale >= 2.5}
          onClick={onZoomIn}
        >
          <ZoomIn size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      <div className="toolbar-group toolbar-paging" role="group" aria-label="Page navigation">
        <button
          type="button"
          className="toolbar-icon-btn"
          aria-label="Previous page"
          title="Previous page"
          disabled={!hasPdf || currentPage <= 1}
          onClick={() => onGoToPage(Math.max(1, currentPage - 1))}
        >
          <ChevronLeft size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>

        <form className="page-jump-form" onSubmit={commitPageInput}>
          <label htmlFor="pdf-page-input" className="sr-only">
            Current page number
          </label>
          <input
            id="pdf-page-input"
            type="text"
            inputMode="numeric"
            className="page-jump-input"
            value={hasPdf ? pageInput : "-"}
            disabled={!hasPdf}
            onChange={(event) => setPageInput(event.target.value.replace(/[^\d]/g, ""))}
            onBlur={() => {
              if (hasPdf) {
                const parsed = Number.parseInt(pageInput, 10);
                if (!Number.isNaN(parsed) && parsed >= 1 && parsed <= totalPages) {
                  onGoToPage(parsed);
                } else {
                  setPageInput(String(currentPage));
                }
              }
            }}
          />
          <span className="page-total-label">
            of {totalPages > 0 ? totalPages : "—"}
          </span>
        </form>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-label="Next page"
          title="Next page"
          disabled={!hasPdf || currentPage >= totalPages}
          onClick={() => onGoToPage(Math.min(totalPages, currentPage + 1))}
        >
          <ChevronRight size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      <div className="toolbar-group" role="group" aria-label="Document actions">
        <div className="toolbar-menu-wrap" ref={moreWrapRef}>
          <button
            type="button"
            className="toolbar-icon-btn"
            aria-label="More document options"
            aria-haspopup="menu"
            aria-expanded={moreMenuOpen}
            title="More options"
            onClick={() => setMoreMenuOpen((prev) => !prev)}
          >
            <MoreVertical size={15} strokeWidth={1.75} aria-hidden="true" />
          </button>

          {moreMenuOpen && (
            <div className="toolbar-dropdown align-right" role="menu">
              <button
                type="button"
                role="menuitem"
                className="dropdown-item"
                onClick={() => {
                  onAttachLocalPdf();
                  setMoreMenuOpen(false);
                }}
              >
                <FolderUp size={13} aria-hidden="true" />
                {hasPdf ? "Replace local PDF preview" : "Load local PDF preview"}
              </button>
              {hasPdf && onDownloadPdf && (
                <button
                  type="button"
                  role="menuitem"
                  className="dropdown-item"
                  onClick={() => {
                    onDownloadPdf();
                    setMoreMenuOpen(false);
                  }}
                >
                  <Download size={13} aria-hidden="true" />
                  Download PDF
                </button>
              )}
              <button
                type="button"
                role="menuitem"
                className="dropdown-item"
                onClick={() => {
                  onToggleFullscreen();
                  setMoreMenuOpen(false);
                }}
              >
                {isFullscreen ? <Minimize2 size={13} aria-hidden="true" /> : <Maximize2 size={13} aria-hidden="true" />}
                {isFullscreen ? "Exit expanded view" : "Expand viewer"}
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-pressed={isFullscreen}
          aria-label={isFullscreen ? "Exit expanded view" : "Expand viewer"}
          title={isFullscreen ? "Exit expanded view" : "Expand viewer"}
          onClick={onToggleFullscreen}
        >
          {isFullscreen ? (
            <Minimize2 size={15} strokeWidth={1.75} aria-hidden="true" />
          ) : (
            <Maximize2 size={15} strokeWidth={1.75} aria-hidden="true" />
          )}
        </button>

        <button
          type="button"
          className="toolbar-icon-btn"
          aria-pressed={assistantOpen}
          aria-label={assistantOpen ? "Hide AI assistant panel" : "Show AI assistant panel"}
          title={assistantOpen ? "Hide assistant panel" : "Show assistant panel"}
          onClick={onToggleAssistant}
        >
          <PanelRight size={15} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
