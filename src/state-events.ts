import { request } from "./client";

export async function readStateEvents<T extends { document: { messages?: unknown } }>(
  lifetime: AbortSignal,
  headers: Record<string, string> | undefined,
  onState: (state: T) => void,
) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  let timeout = setTimeout(abort, 4500);
  lifetime.addEventListener("abort", abort, { once: true });
  try {
    if (lifetime.aborted || document.hidden) return;
    const response = await request("/studio/state/events", undefined, controller.signal, headers);
    if (!response.body || !response.headers.get("content-type")?.startsWith("text/event-stream")) {
      throw new Error("Studio state stream unavailable");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let state: T | undefined;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return;
        buffer += decoder.decode(value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) >= 0) {
          const event = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          if (!event.startsWith("data: ")) continue;
          const changes: Partial<T> = JSON.parse(event.slice(6));
          if (!changes || typeof changes !== "object" || Array.isArray(changes)) {
            throw new Error("Invalid Studio state event");
          }
          if (!state?.document && !changes.document) {
            throw new Error("Studio state stream missing initial document");
          }

          // An empty state delta is a heartbeat. Partial bytes do not prove progress.
          clearTimeout(timeout);
          timeout = setTimeout(abort, 4500);
          if (!Object.keys(changes).length) continue;
          const next = { ...state, ...changes } as T;
          if (!next.document) throw new Error("Invalid Studio state document");
          onState(next);
          if (next.document.messages === undefined) {
            state = next;
          } else {
            const { messages: _messages, ...documentState } = next.document;
            state = { ...next, document: documentState };
          }
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  } finally {
    controller.abort();
    clearTimeout(timeout);
    lifetime.removeEventListener("abort", abort);
  }
}
