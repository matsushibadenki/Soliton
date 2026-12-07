import { invoke } from "@tauri-apps/api/core";
import {
  ArrowUpRight,
  Copy,
  Info,
  MessagesSquare,
  Plus,
  RefreshCw,
  Send,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ChatMath } from "./ChatMath";
import { Modal } from "./PreferencesDialog";
import {
  desktop,
  request,
  StudioResponseError,
  withBackgroundReadDeadline,
} from "./client";
import { words, type Language } from "./i18n";
import { roundtableWords } from "./roundtable-i18n";
import "./roundtable.css";

const providers = {
  chatgpt: { name: "ChatGPT", url: "https://chatgpt.com/" },
  gemini: { name: "Gemini", url: "https://gemini.google.com/" },
};
type Provider = keyof typeof providers;
type Speaker = "user" | Provider;
type Turn = { speaker: Speaker; content: string };
type Room = { id: string; title: string; turns: Turn[] };
type Workspace = { revision: number; rooms: Room[] };
type Change =
  | { action: "create"; title: string }
  | { action: "append"; room: string; turn: Turn }
  | { action: "delete"; room: string };
const endpoint = "/studio/roundtable";

function SharePrompt({
  room,
  provider,
  language,
  close,
  opened,
}: {
  room: Room;
  provider: Provider;
  language: Language;
  close: () => void;
  opened: () => void;
}) {
  const t = roundtableWords[language];
  const target = providers[provider];
  const [userOnly, setUserOnly] = useState(false);
  const [notice, setNotice] = useState("");
  const preview = useRef<HTMLTextAreaElement>(null);
  const messages = room.turns
    .filter((turn) => !userOnly || turn.speaker === "user")
    .map((turn) => ({
      speaker: turn.speaker === "user" ? t.you : providers[turn.speaker].name,
      content: turn.content,
    }));
  const prompt =
    t.prompt(target.name) +
    "\n\n" +
    JSON.stringify({ topic: room.title, messages }, null, 2);

  async function copy() {
    try {
      await navigator.clipboard.writeText(prompt);
      setNotice(t.copied);
    } catch {
      preview.current?.focus();
      preview.current?.select();
      setNotice(t.copyFailed);
    }
  }

  return (
    <Modal
      title={`${t.share} · ${target.name}`}
      language={language}
      onClose={close}
      className="roundtable-share"
    >
      <div className="roundtable-dialog-body">
        <p>{t.review}</p>
        <label className="roundtable-scope">
          <input
            type="checkbox"
            checked={userOnly}
            onChange={(e) => {
              setUserOnly(e.currentTarget.checked);
              setNotice("");
            }}
          />
          {t.userOnly}
        </label>
        <textarea
          ref={preview}
          readOnly
          value={prompt}
          aria-label={t.share}
          rows={12}
        />
        <div className="roundtable-actions">
          <button type="button" className="primary" onClick={() => void copy()}>
            <Copy size={15} />
            {t.copy}
          </button>
          {desktop ? (
            <button
              type="button"
              onClick={() => {
                void invoke("open_roundtable_provider", { provider }).then(
                  opened,
                  () => setNotice(t.openFailed),
                );
              }}
            >
              <ArrowUpRight size={15} />
              {t.open}
            </button>
          ) : (
            <a
              className="roundtable-link"
              href={target.url}
              target="_blank"
              rel="noopener noreferrer"
              onClick={opened}
            >
              <ArrowUpRight size={15} />
              {t.open}
            </a>
          )}
        </div>
        {notice && <p role="status">{notice}</p>}
      </div>
    </Modal>
  );
}

export function Roundtable({
  language,
  active,
}: {
  language: Language;
  active: boolean;
}) {
  const t = roundtableWords[language];
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [selected, setSelected] = useState("");
  const [drafts, setDrafts] = useState<
    Record<string, { speaker: Speaker; content: string }>
  >({});
  const [topic, setTopic] = useState("");
  const [creating, setCreating] = useState(false);
  const [deleting, setDeleting] = useState<Room | null>(null);
  const [handoff, setHandoff] = useState<{
    room: Room;
    provider: Provider;
  } | null>(null);
  const [issue, setIssue] = useState("");
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);
  const inFlight = useRef(false);
  const transcript = useRef<HTMLDivElement>(null);
  const room =
    workspace?.rooms.find((room) => room.id === selected) ??
    workspace?.rooms.at(-1);
  const draft = (room && drafts[room.id]) || {
    speaker: "user" as const,
    content: "",
  };
  const hasQuestion = room?.turns.some((turn) => turn.speaker === "user");
  const tooLong = new TextEncoder().encode(draft.content.trim()).length > 32768;
  const name = (speaker: Speaker) =>
    speaker === "user" ? t.you : providers[speaker].name;

  useEffect(() => {
    if (!active) return;
    let lifetime: AbortController | undefined;
    function refresh() {
      lifetime?.abort();
      const controller = new AbortController();
      lifetime = controller;
      void withBackgroundReadDeadline(controller.signal, async (signal) => {
        const value: Workspace = await request(
          endpoint,
          undefined,
          signal,
        ).then((r) => r.json());
        setWorkspace((current) =>
          current && current.revision > value.revision ? current : value,
        );
        setIssue((current) => (current === "load" ? "" : current));
      }).catch(() => {
        if (!controller.signal.aborted && !inFlight.current) setIssue("load");
      });
    }
    refresh();
    window.addEventListener("focus", refresh);
    return () => {
      window.removeEventListener("focus", refresh);
      lifetime?.abort();
    };
  }, [active, reload]);

  useEffect(() => {
    if (active && transcript.current)
      transcript.current.scrollTop = transcript.current.scrollHeight;
  }, [active, room?.id, room?.turns.length]);

  async function change(action: Change) {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setIssue("");
    try {
      const saved: { workspace: Workspace; room: string } = await request(
        endpoint,
        action,
      ).then((response) => response.json());
      setWorkspace((current) =>
        current && current.revision > saved.workspace.revision
          ? current
          : saved.workspace,
      );
      if (action.action === "create") {
        setSelected(saved.room);
        setCreating(false);
        setTopic("");
      } else {
        setDrafts((current) => {
          const next = { ...current };
          delete next[saved.room];
          return next;
        });
        if (action.action === "delete") setDeleting(null);
      }
    } catch (error) {
      setIssue(
        error instanceof StudioResponseError ? (error.code ?? "save") : "save",
      );
    } finally {
      setBusy(false);
      inFlight.current = false;
    }
  }

  const errorText =
    issue === "load"
      ? t.loadFailed
      : issue === "roundtable_missing"
        ? t.missing
        : issue === "roundtable_full"
          ? t.storageLimit
          : t.saveFailed;
  function openForReply(roomId: string, provider: Provider) {
    setDrafts((current) =>
      current[roomId]?.content
        ? current
        : {
            ...current,
            [roomId]: { speaker: provider, content: "" },
          },
    );
    setHandoff(null);
  }

  return (
    <section className="roundtable" aria-label={t.tab}>
      <header className="roundtable-toolbar">
        <select
          aria-label={t.rooms}
          value={room?.id ?? ""}
          disabled={busy || !workspace?.rooms.length}
          onChange={(e) => setSelected(e.currentTarget.value)}
        >
          {!workspace?.rooms.length && (
            <option value="">{workspace ? t.rooms : t.loading}</option>
          )}
          {workspace?.rooms.map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.title}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => {
            setIssue("");
            setCreating(true);
          }}
          disabled={busy || !workspace}
        >
          <Plus size={15} />
          {t.newRoom}
        </button>
        <button
          type="button"
          className="icon-button"
          disabled={busy}
          aria-label={t.refresh}
          title={t.refresh}
          onClick={() => {
            setIssue("");
            setReload((value) => value + 1);
          }}
        >
          <RefreshCw />
        </button>
        <button
          type="button"
          className="icon-button"
          disabled={busy || !room}
          aria-label={t.deleteRoom}
          title={t.deleteRoom}
          onClick={() => {
            if (room) {
              setIssue("");
              setDeleting(room);
            }
          }}
        >
          <Trash2 />
        </button>
      </header>
      {issue && !creating && !deleting && (
        <p className="notice error" role="alert">
          {errorText}
        </p>
      )}
      {room && (
        <div className="roundtable-body">
          <div className="roundtable-chat">
            <div
              className="roundtable-transcript"
              ref={transcript}
              aria-label={room.title}
            >
              {!room.turns.length && (
                <p className="roundtable-empty">
                  <MessagesSquare size={18} />
                  {t.empty}
                </p>
              )}
              {room.turns.map((turn, index) => (
                <article
                  key={index}
                  className={`roundtable-message ${turn.speaker}`}
                >
                  <div className="message-author">{name(turn.speaker)}</div>
                  <ChatMath content={turn.content} language={language} />
                </article>
              ))}
            </div>
            <form
              className="roundtable-compose"
              onSubmit={(e) => {
                e.preventDefault();
                if (!tooLong && draft.content.trim())
                  void change({ action: "append", room: room.id, turn: draft });
              }}
            >
              <select
                aria-label={t.speaker}
                value={draft.speaker}
                disabled={busy}
                onChange={(e) =>
                  setDrafts({
                    ...drafts,
                    [room.id]: {
                      ...draft,
                      speaker: e.currentTarget.value as Speaker,
                    },
                  })
                }
              >
                <option value="user">{t.you}</option>
                <option value="chatgpt">ChatGPT</option>
                <option value="gemini">Gemini</option>
              </select>
              <textarea
                aria-label={draft.speaker === "user" ? t.comment : t.paste}
                placeholder={draft.speaker === "user" ? t.comment : t.paste}
                rows={3}
                value={draft.content}
                disabled={busy}
                onChange={(e) =>
                  setDrafts({
                    ...drafts,
                    [room.id]: { ...draft, content: e.currentTarget.value },
                  })
                }
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    e.shiftKey &&
                    !e.nativeEvent.isComposing &&
                    !e.repeat
                  ) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }}
              />
              {tooLong && <span role="alert">{t.messageLimit}</span>}
              <button
                className="primary send-circle"
                aria-label={t.add}
                title={t.add}
                type="submit"
                disabled={busy || tooLong || !draft.content.trim()}
              >
                <Send size={15} />
              </button>
            </form>
          </div>
          <aside className="roundtable-handoff" aria-label={t.recipient}>
            <div className="roundtable-handoff-heading">
              <h2>{t.recipient}</h2>
              <span
                className="roundtable-info"
                tabIndex={0}
                aria-label={t.help}
              >
                <Info size={15} />
                <span className="roundtable-tooltip">{t.help}</span>
              </span>
            </div>
            {(["chatgpt", "gemini"] as const).map((provider) => (
              <button
                key={provider}
                type="button"
                disabled={!hasQuestion || busy}
                onClick={() => setHandoff({ room, provider })}
              >
                <span>{providers[provider].name}</span>
                <ArrowUpRight size={16} />
              </button>
            ))}
          </aside>
        </div>
      )}
      {active && creating && (
        <Modal
          title={t.newRoom}
          className="roundtable-create"
          language={language}
          onClose={() => {
            if (!busy) setCreating(false);
          }}
          dismissible={!busy}
        >
          <form
            className="roundtable-dialog-body"
            onSubmit={(e) => {
              e.preventDefault();
              void change({ action: "create", title: topic });
            }}
          >
            <label>
              {t.title}
              <input
                required
                autoFocus
                value={topic}
                maxLength={120}
                disabled={busy}
                onChange={(e) => setTopic(e.currentTarget.value)}
              />
            </label>
            {issue && <p role="alert">{errorText}</p>}
            <button
              className="primary"
              type="submit"
              disabled={busy || !topic.trim()}
            >
              {t.start}
            </button>
          </form>
        </Modal>
      )}
      {active && deleting && (
        <Modal
          title={t.deleteRoom}
          className="roundtable-delete"
          language={language}
          onClose={() => {
            if (!busy) setDeleting(null);
          }}
          dismissible={!busy}
        >
          <div className="roundtable-dialog-body">
            <p>{t.deleteConfirm}</p>
            <strong>{deleting.title}</strong>
            {issue && <p role="alert">{errorText}</p>}
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void change({ action: "delete", room: deleting.id })
              }
            >
              <Trash2 size={15} />
              {t.deleteRoom}
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => setDeleting(null)}
            >
              {words[language].close}
            </button>
          </div>
        </Modal>
      )}
      {active && handoff && (
        <SharePrompt
          {...handoff}
          language={language}
          close={() => setHandoff(null)}
          opened={() => openForReply(handoff.room.id, handoff.provider)}
        />
      )}
    </section>
  );
}
