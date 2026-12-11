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
  const interrupted = () => new StudioResponseError(
    { code: "inference_interrupted" }, "The response was interrupted.",
  );
  if (!r.body) throw interrupted();
  onAccepted();
  const reader = r.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const lineEnd = /\r\n?|\n/g;
  let partialLine = "";
  let skipLf = false;
  const dataLines: string[] = [];
  let done = false;
  let sawFinishReason = false;
  function dispatchFrame() {
    if (!dataLines.length) return;
    const data = (dataLines.length === 1 ? dataLines[0] : dataLines.join("\n")).trim();
    dataLines.length = 0;
    if (data === "[DONE]") {
      done = true;
    } else if (data) {
      const frame = JSON.parse(data);
      if (frame.error) throw new StudioResponseError(frame.error, "Studio stream failed");
      const choice = frame.choices?.[0];
      const delta = choice?.delta?.content;
      if (delta) onDelta(delta);
      if (choice?.finish_reason === "error") throw interrupted();
      sawFinishReason ||= typeof choice?.finish_reason === "string" && choice.finish_reason.length > 0;
    }
  }
  function parseLine(line: string) {
    if (!line) dispatchFrame();
    else if (line === "data") dataLines.push("");
    else if (line.startsWith("data:")) {
      dataLines.push(line.slice(line[5] === " " ? 6 : 5));
    }
  }
  try {
    while (!done) {
      const chunk = await reader.read();
      const text = decoder.decode(chunk.value, { stream: !chunk.done });
      if (text) {
        let start = skipLf && text[0] === "\n" ? 1 : 0;
        lineEnd.lastIndex = start;
        let end;
        while (!done && (end = lineEnd.exec(text))) {
          parseLine(partialLine + text.slice(start, end.index));
          partialLine = "";
          start = lineEnd.lastIndex;
        }
        partialLine += text.slice(start);
        // Treat a CR at the end of one read and an LF at the start of the next as one line ending.
        skipLf = text.endsWith("\r");
      }
      if (chunk.done) {
        if (!done && partialLine) parseLine(partialLine);
        if (!done) dispatchFrame();
        if (!done && !sawFinishReason) throw interrupted();
        break;
      }
    }
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof StudioResponseError) throw error;
    throw interrupted();
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
