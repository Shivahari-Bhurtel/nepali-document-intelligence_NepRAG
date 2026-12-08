import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  AlertCircle,
  ArrowUp,
  ChevronDown,
  FileText,
  Loader2,
  MoreVertical,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import type { ChatThread, Citation, IndexedDocument } from "../types";
import { getDocumentKey } from "../types";
import { AnswerTextWithCitations, SourceCitation } from "./SourceCitation";

interface ChatWorkspaceProps {
  documents: IndexedDocument[];
  activeDocument: IndexedDocument | null;
  threads: ChatThread[];
  activeThread: ChatThread | null;
  busy: boolean;
  onSelectThread: (threadId: string) => void;
  onCreateThread: () => void;
  onRequestDeleteThread: (thread: ChatThread) => void;
  onChangeThreadScope: (sourceFilter: string) => void;
  onSendMessage: (question: string) => void;
  onJumpToCitation: (citation: Citation) => void;
  onTriggerUpload: () => void;
  onCloseAssistantMobile: () => void;
}

const STARTER_PROMPTS = [
  "यस कागजातको मुख्य विषयवस्तु के हो?",
  "यसमा उल्लेख गरिएका मुख्य बुँदाहरू के-के हुन्?",
  "यो विषयलाई सरल भाषामा बुझाउनुहोस्।",
];

export function ChatWorkspace({
  documents,
  activeDocument,
  threads,
  activeThread,
  busy,
  onSelectThread,
  onCreateThread,
  onRequestDeleteThread,
  onChangeThreadScope,
  onSendMessage,
  onJumpToCitation,
  onTriggerUpload,
  onCloseAssistantMobile,
}: ChatWorkspaceProps) {
  const [question, setQuestion] = useState("");
  const [threadMenuOpen, setThreadMenuOpen] = useState(false);
  const [threadActionsOpen, setThreadActionsOpen] = useState(false);
  const [scopeMenuOpen, setScopeMenuOpen] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const threadMenuRef = useRef<HTMLDivElement | null>(null);
  const threadActionsRef = useRef<HTMLDivElement | null>(null);
  const scopeMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeThread?.messages.length, busy]);

  useEffect(() => {
    function handleOutside(event: MouseEvent) {
      const target = event.target as Node;
      if (threadMenuRef.current && !threadMenuRef.current.contains(target)) {
        setThreadMenuOpen(false);
      }
      if (threadActionsRef.current && !threadActionsRef.current.contains(target)) {
        setThreadActionsOpen(false);
      }
      if (scopeMenuRef.current && !scopeMenuRef.current.contains(target)) {
        setScopeMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || busy) return;
    setQuestion("");
    onSendMessage(trimmed);
  }

  const currentScopeSource = activeThread?.sourceFilter ?? activeDocument?.source ?? "";
  const scopedDoc = useMemo(
    () => documents.find((doc) => doc.source === currentScopeSource) ?? null,
    [documents, currentScopeSource],
  );

  const scopeLabel = scopedDoc
    ? scopedDoc.filename ?? "Selected document"
    : "All indexed documents";

  const lastAssistantModel = useMemo(() => {
    const msgs = activeThread?.messages ?? [];
    for (let i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i].result?.model_name) return msgs[i].result!.model_name;
    }
    return "";
  }, [activeThread?.messages]);

  return (
    <aside className="assistant-pane" aria-label="AI assistant">
      <div className="assistant-panel ask-panel">
        <div className="ask-subheader">
          <div className="thread-dropdown-wrap" ref={threadMenuRef}>
            <button
              type="button"
              className="thread-selector-btn"
              onClick={() => setThreadMenuOpen((prev) => !prev)}
              aria-expanded={threadMenuOpen}
              aria-haspopup="menu"
              title={activeThread?.title ?? "New conversation"}
            >
              <span className="thread-selector-title">
                {activeThread?.title ?? "New conversation"}
              </span>
              <ChevronDown size={14} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
            </button>

            {threadMenuOpen && (
              <div className="toolbar-dropdown thread-menu" role="menu" aria-label="Conversations">
                <button
                  type="button"
                  role="menuitem"
                  className="dropdown-item"
                  onClick={() => {
                    onCreateThread();
                    setThreadMenuOpen(false);
                  }}
                >
                  <Plus size={13} aria-hidden="true" />
                  New conversation
                </button>
                {threads.length > 0 && <div className="dropdown-divider" role="separator" />}
                {threads.map((thread) => (
                  <button
                    key={thread.id}
                    type="button"
                    role="menuitem"
                    className={`dropdown-item ${activeThread?.id === thread.id ? "is-selected" : ""}`}
                    onClick={() => {
                      onSelectThread(thread.id);
                      setThreadMenuOpen(false);
                    }}
                  >
                    <span className="dropdown-item-truncate">{thread.title}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="ask-subheader-actions">
            <button
              type="button"
              className="toolbar-icon-btn"
              onClick={onCreateThread}
              aria-label="New chat"
              title="New chat"
            >
              <Plus size={15} strokeWidth={1.75} />
            </button>

            <div className="toolbar-menu-wrap" ref={threadActionsRef}>
              <button
                type="button"
                className="toolbar-icon-btn"
                aria-label="Conversation options"
                aria-haspopup="menu"
                aria-expanded={threadActionsOpen}
                onClick={() => setThreadActionsOpen((prev) => !prev)}
              >
                <MoreVertical size={15} strokeWidth={1.75} />
              </button>

              {threadActionsOpen && activeThread && (
                <div className="toolbar-dropdown align-right" role="menu">
                  <button
                    type="button"
                    role="menuitem"
                    className="dropdown-item is-danger"
                    onClick={() => {
                      onRequestDeleteThread(activeThread);
                      setThreadActionsOpen(false);
                    }}
                  >
                    <Trash2 size={13} aria-hidden="true" />
                    Delete conversation
                  </button>
                </div>
              )}
            </div>
            <button
              type="button"
              className="icon-btn-xs mobile-only"
              onClick={onCloseAssistantMobile}
              aria-label="Close assistant panel"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="ask-messages-scroll" aria-live="polite" aria-busy={busy}>
          {!activeThread || activeThread.messages.length === 0 ? (
            <div className="ask-empty-state">
              <div className="ask-empty-title">आफ्ना प्रश्नहरू सोध्नुहोस्।</div>

              <div className="starter-prompts">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="starter-prompt-btn"
                    disabled={busy || documents.length === 0}
                    onClick={() => onSendMessage(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="ask-messages-list">
              {activeThread.messages.map((message) =>
                message.role === "user" ? (
                  <div key={message.id} className="chat-msg chat-msg-user">
                    <div className="chat-user-bubble">{message.content}</div>
                    <time className="chat-timestamp">
                      {new Date(message.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </time>
                  </div>
                ) : (
                  <article key={message.id} className="chat-msg chat-msg-assistant">
                    {message.error ? (
                      <div className="inline-notice error" role="alert">
                        <AlertCircle size={15} aria-hidden="true" />
                        <span>{message.error}</span>
                      </div>
                    ) : message.result ? (
                      <>
                        <div className="assistant-meta-line">
                          <span>
                            Retrieved{" "}
                            {typeof message.result.retrieval_metadata.retrieved_count === "number"
                              ? `${message.result.retrieval_metadata.retrieved_count} passages`
                              : "context"}
                          </span>
                          <span>·</span>
                          <span>{message.result.model_name}</span>
                        </div>
                        <AnswerTextWithCitations
                          answer={message.result.answer}
                          citations={message.result.citations}
                          sourceReferences={message.result.source_references}
                          onJumpToCitation={onJumpToCitation}
                        />
                        <SourceCitation
                          citations={message.result.citations}
                          sourceReferences={message.result.source_references}
                          onJumpToCitation={onJumpToCitation}
                        />
                      </>
                    ) : (
                      <p className="answer-prose">{message.content}</p>
                    )}
                    <time className="chat-timestamp">
                      {new Date(message.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </time>
                  </article>
                ),
              )}

              {busy && (
                <div className="chat-thinking-row" role="status">
                  <Loader2 size={14} className="spin-icon" aria-hidden="true" />
                  <span>Retrieving passages and generating response…</span>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Composer matching reference image */}
        <div className="ask-composer-dock">
          <form className="ask-composer-card" onSubmit={handleSubmit}>
            <div className="composer-context-bar" ref={scopeMenuRef}>
              <button
                type="button"
                className="composer-context-pill"
                onClick={() => setScopeMenuOpen((prev) => !prev)}
                aria-expanded={scopeMenuOpen}
                aria-haspopup="menu"
                title="Change search scope"
              >
                <FileText size={13} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
                <span className="composer-context-name">{scopeLabel}</span>
                <ChevronDown size={12} className="muted-icon" aria-hidden="true" />
              </button>

              {scopeMenuOpen && (
                <div className="toolbar-dropdown scope-menu" role="menu" aria-label="Query scope">
                  <button
                    type="button"
                    role="menuitemradio"
                    aria-checked={currentScopeSource === ""}
                    className={`dropdown-item ${currentScopeSource === "" ? "is-selected" : ""}`}
                    onClick={() => {
                      onChangeThreadScope("");
                      setScopeMenuOpen(false);
                    }}
                  >
                    All indexed documents ({documents.length})
                  </button>
                  {documents.length > 0 && <div className="dropdown-divider" role="separator" />}
                  {documents
                    .filter((doc) => doc.source)
                    .map((doc) => {
                      const src = doc.source ?? "";
                      const selected = currentScopeSource === src;
                      return (
                        <button
                          key={getDocumentKey(doc)}
                          type="button"
                          role="menuitemradio"
                          aria-checked={selected}
                          className={`dropdown-item ${selected ? "is-selected" : ""}`}
                          onClick={() => {
                            onChangeThreadScope(src);
                            setScopeMenuOpen(false);
                          }}
                        >
                          <span className="dropdown-item-truncate">
                            {doc.filename ?? "Untitled document"}
                          </span>
                        </button>
                      );
                    })}
                </div>
              )}
            </div>

            <label htmlFor="ask-composer-input" className="sr-only">
              Ask about files in view
            </label>
            <textarea
              id="ask-composer-input"
              className="composer-textarea"
              rows={2}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={
                documents.length === 0
                  ? "Upload a PDF document first…"
                  : "Ask about files in view…"
              }
              maxLength={10_000}
              disabled={busy || documents.length === 0}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />

            <div className="composer-footer">
              <div className="composer-model-status">
                <span>{lastAssistantModel}</span>
              </div>

              <div className="composer-footer-actions">
                <button
                  type="button"
                  className="composer-attach-btn"
                  onClick={onTriggerUpload}
                  aria-label="Upload another PDF"
                  title="Upload PDF"
                >
                  <Plus size={15} strokeWidth={1.75} />
                </button>
                <button
                  type="submit"
                  className="composer-send-btn"
                  disabled={busy || !question.trim() || documents.length === 0}
                  aria-label="Send question"
                >
                  <ArrowUp size={15} strokeWidth={2} />
                </button>
              </div>
            </div>
          </form>
        </div>
      </div>

    </aside>
  );
}
