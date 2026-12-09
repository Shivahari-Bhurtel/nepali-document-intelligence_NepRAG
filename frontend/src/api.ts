import type {
  ChatRequest,
  ChatResponse,
  DocumentsResponse,
  HealthResponse,
} from "./types";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
export const API_BASE_URL = configuredBaseUrl.replace(/\/+$/, "");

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

export async function getDocumentPdf(documentId: string): Promise<Blob> {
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

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}
