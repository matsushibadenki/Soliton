import { invoke } from "@tauri-apps/api/core";
export const desktop = "__TAURI_INTERNALS__" in window;
let credentials: { url: string; token: string; stateEvents?: boolean };
export class StudioResponseError extends Error {
  readonly code?: string;

  constructor(detail: { message?: unknown; code?: unknown } | null, fallback: string) {
    super(typeof detail?.message === "string" && detail.message ? detail.message : fallback);
    this.code = typeof detail?.code === "string" ? detail.code : undefined;
  }
}

async function checked(r: Response) {
  if (!r.ok) {
    const b = await r.json().catch(() => null);
    throw new StudioResponseError(b?.error, "HTTP " + r.status);
  }
  return r;
}
export async function connect(signal?: AbortSignal) {
  credentials = desktop
    ? await invoke("connection")
    : await fetch("/studio/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
        signal,
      })
        .then(checked)
        .then((r) => r.json());
  return credentials;
}
export function desktopStateEventsEnabled() {
  return desktop && credentials?.stateEvents === true;
}
export function token() {
  return credentials?.token || "";
}
export function realtimeSocket() {
  const url = new URL("/v1/realtime", desktop ? credentials.url : location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return new WebSocket(url, ["soliton.realtime", "soliton-token." + token()]);
}
export async function request(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  extraHeaders?: Record<string, string>,
) {
  return checked(
    await fetch((desktop ? credentials.url : "") + path, {
      method: body === undefined ? "GET" : "POST",
      headers: {
        "Content-Type": "application/json",
        "x-studio-token": credentials.token,
        ...extraHeaders,
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    }),
  );
}
// Bound background reads through response decoding as well as response headers.
export async function withBackgroundReadDeadline<T>(
  lifetime: AbortSignal,
  read: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  lifetime.throwIfAborted();
  const controller = new AbortController();
  const abort = () => controller.abort(lifetime.reason);
  lifetime.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(
    () => controller.abort(new DOMException("Studio read timed out", "TimeoutError")),
    5000,
  );
  try {
    return await read(controller.signal);
  } finally {
    clearTimeout(timer);
    lifetime.removeEventListener("abort", abort);
  }
}

export async function action(
  action: string,
  data: Record<string, unknown> = {},
) {
  return request("/studio/action", { action, ...data }).then((r) => r.json());
}
export async function streamChat(
  body: unknown,
  signal: AbortSignal,
  onAccepted: () => void,
  onDelta: (text: string) => void,
) {
  const r = await request("/studio/chat", body, signal);
  if (!r.body) throw new Error("Empty response");
  onAccepted();
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = false;
  function parse(event: string) {
    for (const line of event.split("\n")) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") {
        done = true;
        continue;
      }
      if (!data) continue;
      const v = JSON.parse(data);
      if (v.error) throw new StudioResponseError(v.error, "Studio stream failed");
      const delta = v.choices?.[0]?.delta?.content;
      if (delta) onDelta(delta);
    }
  }
  try {
    while (!done) {
      const chunk = await reader.read();
      buffer = (
        buffer + decoder.decode(chunk.value, { stream: !chunk.done })
      ).replace(/\r\n/g, "\n");
      let end;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        parse(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
      }
      if (chunk.done) {
        if (buffer.trim()) parse(buffer);
        break;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
