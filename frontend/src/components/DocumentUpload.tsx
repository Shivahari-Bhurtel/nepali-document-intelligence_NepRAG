import { useId, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Loader2,
  RotateCcw,
  Upload,
  X,
} from "lucide-react";
import { MAX_UPLOAD_BYTES } from "../api";
import type { IndexedDocument, UploadTask } from "../types";

interface DocumentUploadProps {
  documents: IndexedDocument[];
  tasks: UploadTask[];
  onStartUpload: (files: File[]) => void;
  onRetryTask: (taskId: string) => void;
  onDismissTask: (taskId: string) => void;
  compact?: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentUpload({
  documents,
  tasks,
  onStartUpload,
  onRetryTask,
  onDismissTask,
  compact = false,
}: DocumentUploadProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [validationNotice, setValidationNotice] = useState<string | null>(null);

  function validateAndQueue(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const validFiles: File[] = [];
    const notices: string[] = [];

    const existingFilenames = new Set(
      documents
        .map((doc) => doc.filename?.trim().toLowerCase())
        .filter((name): name is string => Boolean(name)),
    );
    const activeUploadFilenames = new Set(
      tasks
        .filter((task) => task.status === "uploading" || task.status === "processing")
        .map((task) => task.filename.trim().toLowerCase()),
    );
    const batchSeen = new Set<string>();

    for (const file of files) {
      const normalizedName = file.name.trim().toLowerCase();
      const isPdf =
        normalizedName.endsWith(".pdf") || file.type === "application/pdf";

      if (!isPdf) {
        notices.push(`"${file.name}" skipped: only PDF files are supported.`);
        continue;
      }
      if (file.size === 0) {
        notices.push(`"${file.name}" skipped: file is empty.`);
        continue;
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        notices.push(
          `"${file.name}" exceeds the ${formatBytes(MAX_UPLOAD_BYTES)} backend upload limit.`,
        );
        continue;
      }
      if (activeUploadFilenames.has(normalizedName) || batchSeen.has(normalizedName)) {
        notices.push(`"${file.name}" is already queued for upload.`);
        continue;
      }
      if (existingFilenames.has(normalizedName)) {
        notices.push(
          `"${file.name}" is already indexed in your library. Duplicate upload skipped.`,
        );
        continue;
      }

      batchSeen.add(normalizedName);
      validFiles.push(file);
    }

    setValidationNotice(notices.length > 0 ? notices.join(" ") : null);
    if (validFiles.length > 0) {
      onStartUpload(validFiles);
    }
  }

  function handleInputChange(event: ChangeEvent<HTMLInputElement>) {
    validateAndQueue(event.target.files);
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    validateAndQueue(event.dataTransfer.files);
  }

  return (
    <div className={compact ? "upload-wrapper compact" : "upload-wrapper"}>
      <div
        className={`upload-dropzone ${dragging ? "is-dragging" : ""} ${compact ? "is-compact" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
            setDragging(false);
          }
        }}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          className="sr-only"
          onChange={handleInputChange}
        />

        <div className="dropzone-icon" aria-hidden="true">
          <Upload size={compact ? 18 : 22} strokeWidth={1.75} />
        </div>

        <div className="dropzone-copy">
          <h2 className="dropzone-title">कागजातहरू अपलोड गर्नुहोस्</h2>
          <p className="dropzone-subtitle">PDF फाइलहरू यहाँ तान्नुहोस् र छोड्नुहोस्</p>
        </div>

        <div className="dropzone-actions">
          <button
            type="button"
            className="btn-primary"
            onClick={() => inputRef.current?.click()}
          >
            फाइलहरू छान्नुहोस्
          </button>
        </div>

        <p className="dropzone-meta">
          समर्थित ढाँचा: {formatBytes(MAX_UPLOAD_BYTES).replace(/[0-9]/g, (digit) => "०१२३४५६७८९"[Number(digit)])} सम्मको PDF · नेपाली र अंग्रेजी OCR
        </p>
      </div>

      {validationNotice && (
        <div className="inline-notice warning" role="alert">
          <AlertCircle size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>{validationNotice}</span>
          <button
            type="button"
            className="icon-btn-xs"
            onClick={() => setValidationNotice(null)}
            aria-label="Dismiss notice"
          >
            <X size={13} />
          </button>
        </div>
      )}

      {tasks.length > 0 && (
        <ul className="upload-task-list" aria-label="Upload status">
          {tasks.map((task) => (
            <li key={task.id} className={`upload-task-item status-${task.status}`}>
              <div className="upload-task-main">
                <FileText size={16} strokeWidth={1.75} className="task-file-icon" aria-hidden="true" />
                <div className="upload-task-info">
                  <div className="upload-task-top">
                    <span className="upload-task-name" title={task.filename}>
                      {task.filename}
                    </span>
                    <span className="upload-task-size">{formatBytes(task.sizeBytes)}</span>
                  </div>

                  {task.status === "uploading" && (
                    <div className="upload-task-progress">
                      <progress max={100} value={task.progress} aria-label={`Uploading ${task.filename}`} />
                      <span>Uploading {task.progress}%</span>
                    </div>
                  )}

                  {task.status === "processing" && (
                    <div className="upload-task-status">
                      <Loader2 size={13} className="spin-icon" aria-hidden="true" />
                      <span>Processing PDF pages, running OCR &amp; indexing vectors…</span>
                    </div>
                  )}

                  {task.status === "completed" && task.result && (
                    <div className="upload-task-status is-success">
                      <CheckCircle2 size={13} aria-hidden="true" />
                      <span>
                        Completed · {task.result.page_count} pages · {task.result.chunk_count} chunks indexed
                      </span>
                    </div>
                  )}

                  {task.status === "failed" && (
                    <div className="upload-task-status is-error">
                      <AlertCircle size={13} aria-hidden="true" />
                      <span>{task.error ?? "Upload failed."}</span>
                    </div>
                  )}
                </div>

                <div className="upload-task-actions">
                  {task.status === "failed" && (
                    <button
                      type="button"
                      className="btn-secondary btn-xs"
                      onClick={() => onRetryTask(task.id)}
                    >
                      <RotateCcw size={12} aria-hidden="true" />
                      Retry
                    </button>
                  )}
                  {(task.status === "completed" || task.status === "failed") && (
                    <button
                      type="button"
                      className="icon-btn-xs"
                      onClick={() => onDismissTask(task.id)}
                      aria-label={`Dismiss ${task.filename}`}
                    >
                      <X size={14} />
                    </button>
                  )}
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
