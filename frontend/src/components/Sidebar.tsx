import { useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  FileText,
  Folder,
  FolderOpen,
  HelpCircle,
  Home,
  Library,
  MessageSquare,
  Plus,
  Search,
  Settings,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import type {
  ApiStatus,
  ChatThread,
  IndexedDocument,
  SidebarTab,
  WorkspaceView,
} from "../types";
import { getDocumentKey } from "../types";

interface SidebarProps {
  isOpen: boolean;
  onCloseMobile: () => void;
  activeView: WorkspaceView;
  onNavigateView: (view: WorkspaceView) => void;
  sidebarTab: SidebarTab;
  onChangeSidebarTab: (tab: SidebarTab) => void;
  documents: IndexedDocument[];
  activeDocKey: string | null;
  onSelectDocument: (doc: IndexedDocument) => void;
  onRequestRemoveDocument: (doc: IndexedDocument) => void;
  onTriggerUpload: () => void;
  threads: ChatThread[];
  activeThreadId: string | null;
  onSelectThread: (threadId: string) => void;
  onCreateNewChat: () => void;
  onRequestDeleteThread: (thread: ChatThread) => void;
  onOpenSettings: () => void;
  onOpenSupport: () => void;
  apiStatus: ApiStatus;
}

interface DocumentGroup {
  id: string;
  label: string;
  items: IndexedDocument[];
}

function groupDocuments(documents: IndexedDocument[]): DocumentGroup[] {
  const uploaded: IndexedDocument[] = [];
  const corpus: IndexedDocument[] = [];

  for (const doc of documents) {
    const src = doc.source ?? "";
    if (src.includes("/uploads/") || src.includes("\\uploads\\")) {
      uploaded.push(doc);
    } else {
      corpus.push(doc);
    }
  }

  const groups: DocumentGroup[] = [];
  if (uploaded.length > 0) {
    groups.push({ id: "uploaded", label: "अपलोड गरिएका कागजात", items: uploaded });
  }
  if (corpus.length > 0) {
    groups.push({ id: "corpus", label: "Indexed library", items: corpus });
  }
  return groups;
}

export function Sidebar({
  isOpen,
  onCloseMobile,
  activeView,
  onNavigateView,
  sidebarTab,
  onChangeSidebarTab,
  documents,
  activeDocKey,
  onSelectDocument,
  onRequestRemoveDocument,
  onTriggerUpload,
  threads,
  activeThreadId,
  onSelectThread,
  onCreateNewChat,
  onRequestDeleteThread,
  onOpenSettings,
  onOpenSupport,
  apiStatus,
}: SidebarProps) {
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({
    uploaded: true,
    corpus: true,
  });
  const [workspaceMenuOpen, setWorkspaceMenuOpen] = useState(false);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const normalizedQuery = searchQuery.trim().toLowerCase();

  const filteredDocuments = useMemo(() => {
    if (!normalizedQuery) return documents;
    return documents.filter((doc) =>
      (doc.filename ?? "Untitled document").toLowerCase().includes(normalizedQuery),
    );
  }, [documents, normalizedQuery]);

  const filteredThreads = useMemo(() => {
    if (!normalizedQuery) return threads;
    return threads.filter((thread) =>
      thread.title.toLowerCase().includes(normalizedQuery) ||
      thread.messages.some((m) => m.content.toLowerCase().includes(normalizedQuery)),
    );
  }, [threads, normalizedQuery]);

  const groups = useMemo(() => groupDocuments(filteredDocuments), [filteredDocuments]);

  function toggleGroup(id: string) {
    setExpandedGroups((prev) => ({ ...prev, [id]: !(prev[id] ?? true) }));
  }

  function handleSearchClick() {
    setSearchOpen((prev) => {
      const next = !prev;
      if (next) {
        requestAnimationFrame(() => searchInputRef.current?.focus());
      } else {
        setSearchQuery("");
      }
      return next;
    });
  }

  const statusLabel =
    apiStatus === "online"
      ? "API & llama.cpp ready"
      : apiStatus === "generation-offline"
        ? "API ready · llama.cpp offline"
        : apiStatus === "checking"
          ? "Connecting…"
          : "API offline";

  return (
    <aside
      className={`app-sidebar ${isOpen ? "is-open" : ""}`}
      aria-label="Workspace navigation"
    >
      <div className="sidebar-header">
        <div className="workspace-switcher-wrap">
          <button
            type="button"
            className="workspace-switcher"
            onClick={() => setWorkspaceMenuOpen((prev) => !prev)}
            aria-expanded={workspaceMenuOpen}
            aria-haspopup="true"
          >
            <span className="workspace-name">ज्ञानसेतु</span>
            <ChevronDown size={14} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
          </button>

          {workspaceMenuOpen && (
            <div className="workspace-popover" role="status">
              <div className="workspace-popover-title">ज्ञानसेतु</div>
              <div className="workspace-popover-row">
                <span className={`status-dot status-${apiStatus}`} aria-hidden="true" />
                <span>{statusLabel}</span>
              </div>
              <div className="workspace-popover-meta">
                {documents.length} indexed {documents.length === 1 ? "PDF" : "PDFs"}
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onCloseMobile}
          aria-label="Close sidebar"
        >
          <X size={16} />
        </button>
      </div>

      <nav className="sidebar-primary-nav" aria-label="Main">
        <button
          type="button"
          className="sidebar-nav-item"
          onClick={() => {
            onCreateNewChat();
            onCloseMobile();
          }}
        >
          <SquarePen size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Create (सिर्जना)</span>
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${activeView === "home" ? "is-active" : ""}`}
          onClick={() => {
            onNavigateView("home");
            onCloseMobile();
          }}
          aria-current={activeView === "home" ? "page" : undefined}
        >
          <Home size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Home (घर)</span>
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${activeView === "library" ? "is-active" : ""}`}
          onClick={() => {
            onNavigateView("library");
            onCloseMobile();
          }}
          aria-current={activeView === "library" ? "page" : undefined}
        >
          <Library size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Library (लाइब्रेरी)</span>
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${searchOpen ? "is-active" : ""}`}
          onClick={handleSearchClick}
          aria-expanded={searchOpen}
        >
          <Search size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Search (सर्च)</span>
        </button>
      </nav>

      {searchOpen && (
        <div className="sidebar-search-box">
          <Search size={13} strokeWidth={1.75} className="muted-icon" aria-hidden="true" />
          <input
            ref={searchInputRef}
            type="search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder={sidebarTab === "files" ? "Filter documents…" : "Filter chats…"}
            aria-label="Filter workspace items"
          />
          {searchQuery && (
            <button
              type="button"
              className="icon-btn-xs"
              onClick={() => setSearchQuery("")}
              aria-label="Clear filter"
            >
              <X size={12} />
            </button>
          )}
        </div>
      )}

      <div className="sidebar-segment" role="tablist" aria-label="Workspace lists">
        <button
          type="button"
          role="tab"
          aria-selected={sidebarTab === "files"}
          className={`segment-btn ${sidebarTab === "files" ? "is-selected" : ""}`}
          onClick={() => onChangeSidebarTab("files")}
        >
          Files (फाइलहरू)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={sidebarTab === "chats"}
          className={`segment-btn ${sidebarTab === "chats" ? "is-selected" : ""}`}
          onClick={() => onChangeSidebarTab("chats")}
        >
          Chats (कुराकानी)
        </button>
      </div>

      <div className="sidebar-scroll-region">
        {sidebarTab === "files" ? (
          <div className="sidebar-files-tree">
            {groups.length === 0 ? (
              <div className="sidebar-empty-state">
                <p>
                  {normalizedQuery
                    ? "No matching documents"
                    : "No uploaded documents yet."}
                </p>
                {!normalizedQuery && (
                  <button
                    type="button"
                    className="sidebar-inline-action"
                    onClick={() => {
                      onTriggerUpload();
                      onCloseMobile();
                    }}
                  >
                    <Plus size={13} aria-hidden="true" />
                    <span className="sidebar-upload-label">
                      <span>Upload PDF</span>
                      <span className="sidebar-upload-translation">(PDF अपलोड)</span>
                    </span>
                  </button>
                )}
              </div>
            ) : (
              groups.map((group) => {
                const isExpanded = expandedGroups[group.id] ?? true;
                return (
                  <div key={group.id} className="tree-group">
                    <button
                      type="button"
                      className="tree-group-toggle"
                      onClick={() => toggleGroup(group.id)}
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? (
                        <ChevronDown size={13} className="tree-chevron" aria-hidden="true" />
                      ) : (
                        <ChevronRight size={13} className="tree-chevron" aria-hidden="true" />
                      )}
                      {isExpanded ? (
                        <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
                      ) : (
                        <Folder size={14} strokeWidth={1.75} aria-hidden="true" />
                      )}
                      <span className="tree-group-label">{group.label}</span>
                      <span className="tree-group-count">{group.items.length}</span>
                    </button>

                    {isExpanded && (
                      <ul className="tree-item-list">
                        {group.items.map((doc) => {
                          const key = getDocumentKey(doc);
                          const isSelected = activeView === "workspace" && activeDocKey === key;
                          return (
                            <li key={key} className={`tree-item-row ${isSelected ? "is-active" : ""}`}>
                              <button
                                type="button"
                                className="tree-item-btn"
                                onClick={() => {
                                  onSelectDocument(doc);
                                  onCloseMobile();
                                }}
                                title={doc.filename ?? "Untitled document"}
                              >
                                <FileText size={14} strokeWidth={1.75} aria-hidden="true" />
                                <span className="tree-item-label">
                                  {doc.filename ?? "Untitled document"}
                                </span>
                              </button>
                              <button
                                type="button"
                                className="tree-item-delete"
                                onClick={() => onRequestRemoveDocument(doc)}
                                aria-label={`Delete ${doc.filename ?? "document"}`}
                                title="Delete document and indexed chunks"
                              >
                                <Trash2 size={12} />
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </div>
                );
              })
            )}

            {documents.length > 0 && (
              <button
                type="button"
                className="sidebar-upload-trigger"
                onClick={() => {
                  onTriggerUpload();
                  onCloseMobile();
                }}
              >
                <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                <span className="sidebar-upload-label">
                  <span>Upload PDF</span>
                  <span className="sidebar-upload-translation">(PDF अपलोड)</span>
                </span>
              </button>
            )}
          </div>
        ) : (
          <div className="sidebar-chats-list">
            {filteredThreads.length === 0 ? (
              <div className="sidebar-empty-state">
                <p>{normalizedQuery ? "No matching conversations" : "No chat history yet."}</p>
                {!normalizedQuery && (
                  <button
                    type="button"
                    className="sidebar-inline-action"
                    onClick={() => {
                      onCreateNewChat();
                      onCloseMobile();
                    }}
                  >
                    <Plus size={13} aria-hidden="true" />
                    New chat
                  </button>
                )}
              </div>
            ) : (
              <ul className="tree-item-list">
                {filteredThreads.map((thread) => {
                  const isSelected = activeThreadId === thread.id;
                  return (
                    <li key={thread.id} className={`tree-item-row ${isSelected ? "is-active" : ""}`}>
                      <button
                        type="button"
                        className="tree-item-btn"
                        onClick={() => {
                          onSelectThread(thread.id);
                          onCloseMobile();
                        }}
                        title={thread.title}
                      >
                        <MessageSquare size={14} strokeWidth={1.75} aria-hidden="true" />
                        <span className="tree-item-label">{thread.title}</span>
                      </button>
                      <button
                        type="button"
                        className="tree-item-delete"
                        onClick={() => onRequestDeleteThread(thread)}
                        aria-label={`Delete chat ${thread.title}`}
                        title="Delete chat"
                      >
                        <Trash2 size={12} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}
      </div>

      <div className="sidebar-footer">
        <button
          type="button"
          className="sidebar-nav-item"
          onClick={() => {
            onOpenSettings();
            onCloseMobile();
          }}
        >
          <Settings size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Settings (सेटिङ)</span>
        </button>

        <button
          type="button"
          className="sidebar-nav-item"
          onClick={() => {
            onOpenSupport();
            onCloseMobile();
          }}
        >
          <HelpCircle size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>Support (सहयोग)</span>
        </button>
      </div>
    </aside>
  );
}
