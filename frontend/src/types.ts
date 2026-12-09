export interface Citation {
  reference_id: number;
  source: string | null;
  source_filename: string | null;
  physical_page: number | null;
  printed_page: string | null;
  chunk_index: number | null;
  extraction_method: string | null;
  extraction_quality: string | null;
  review_required: boolean | null;
  quality_flags: string[];
  score: number | null;
}

export interface ChatRequest {
  question: string;
  source?: string;
}

export interface ChatResponse {
  question: string;
  answer: string;
  citations: Citation[];
  source_references: Citation[];
  retrieval_metadata: Record<string, unknown>;
  model_name: string;
  response_metadata: Record<string, unknown>;
}

export interface IndexedDocument {
  document_id: string | null;
  source: string | null;
  filename: string | null;
  chunk_count: number;
  indexed_page_count: number;
}

const BOOK_DISPLAY_TITLES: Record<string, string> = {
  "munamadan.pdf": "मुनामदन",
  "champa_print.pdf": "चम्पा",
  "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": "शकुन्तला महाकाव्य",
};

export function getBookDisplayTitle(filename: string | null): string {
  if (!filename) return "Unknown document";
  return BOOK_DISPLAY_TITLES[filename] ?? filename;
}

export interface DocumentsResponse {
  documents: IndexedDocument[];
  count: number;
}

export interface HealthResponse {
  status: string;
  generation_status: string;
}

export type ApiStatus = "checking" | "online" | "generation-offline" | "offline";

export type WorkspaceView = "home" | "library" | "workspace";
export type SidebarTab = "files" | "chats";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  result?: ChatResponse;
  error?: string;
}

export interface ChatThread {
  id: string;
  title: string;
  sourceFilter: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export function getDocumentKey(doc: Pick<IndexedDocument, "document_id" | "source" | "filename">): string {
  return doc.document_id || doc.source || doc.filename || "unknown-document";
}
