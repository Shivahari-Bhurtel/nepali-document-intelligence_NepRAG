import type {
  ChatRequest,
  ChatResponse,
  DocumentsResponse,
  HealthResponse,
  IngestionResponse,
} from "./types";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
export const API_BASE_URL = configuredBaseUrl.replace(/\/+$/, "");
export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

function extractErrorDetail(rawText: string, status: number): string {
  let detail = `Request failed (${status}).`;
  try {
    const body: unknown = JSON.parse(rawText);
    if (
      typeof body === "object" &&
      body !== null &&
      "detail" in body &&
      typeof body.detail === "string"
    ) {
      detail = body.detail;
    }
  } catch {
    // Keep status fallback when error response is empty or non-JSON.
  }
  return detail;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error("Could not reach the ज्ञानसेतु API. Check that the backend is running.");
  }

  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(extractErrorDetail(text, response.status));
  }

  return (await response.json()) as T;
}

export function getDocuments(): Promise<DocumentsResponse> {
  return request<DocumentsResponse>("/documents");
}

export async function getUploadedPdf(documentId: string): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/pdf`);
  } catch {
    throw new Error("Could not reach the ज्ञानसेतु API. Check that the backend is running.");
  }
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(extractErrorDetail(text, response.status));
  }
  return response.blob();
}

export function deleteIndexedDocument(documentId: string): Promise<{ deleted: boolean }> {
  return request<{ deleted: boolean }>(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}

export function askQuestion(payload: ChatRequest): Promise<ChatResponse> {
  return request<ChatResponse>("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function uploadPdf(file: File): Promise<IngestionResponse> {
  const form = new FormData();
  form.append("file", file);
  return request<IngestionResponse>("/documents/upload", {
    method: "POST",
    body: form,
  });
}

export function uploadPdfWithProgress(
  file: File,
  callbacks?: {
    onUploadProgress?: (percent: number) => void;
    onProcessing?: () => void;
  },
): Promise<IngestionResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);

    xhr.open("POST", `${API_BASE_URL}/documents/upload`);

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && event.total > 0) {
        const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
        callbacks?.onUploadProgress?.(percent);
        if (percent >= 100) {
          callbacks?.onProcessing?.();
        }
      }
    });

    xhr.upload.addEventListener("load", () => {
      callbacks?.onUploadProgress?.(100);
      callbacks?.onProcessing?.();
    });

    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as IngestionResponse);
        } catch {
          reject(new Error("Invalid JSON response received from upload endpoint."));
        }
      } else {
        reject(new Error(extractErrorDetail(xhr.responseText, xhr.status)));
      }
    });

    xhr.addEventListener("error", () => {
      reject(new Error("Could not reach the ज्ञानसेतु API. Check that the backend is running."));
    });

    xhr.addEventListener("abort", () => {
      reject(new Error("PDF upload was cancelled."));
    });

    xhr.send(form);
  });
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}
