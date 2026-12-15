import assert from "node:assert/strict";
import { test } from "node:test";

globalThis.window = {};
const { connect, streamChat, StudioResponseError } =
  await import("../src/client.ts");

function useStream(t, bytes, chunkWidth, readFailure = false) {
  t.mock.method(globalThis, "fetch", async (path) => {
    if (path === "/studio/session") return Response.json({ token: "fixture" });
    assert.equal(path, "/studio/chat");
    let offset = 0;
    const width = chunkWidth();
    return new Response(
      new ReadableStream({
        pull(controller) {
          if (offset >= bytes.length) {
            if (readFailure) controller.error(new TypeError("Response body disconnected"));
            else controller.close();
            return;
          }
          controller.enqueue(bytes.subarray(offset, offset + width));
          offset += width;
        },
      }),
    );
  });
}

test("chat parses the entire event across every byte chunk width", async (t) => {
  const text =
    "\ufeff: keep-alive\r\n\n" +
    "event: completion\n" +
    'data: {"choices":[\r' +
    'data: {"delta":{"content":"Answer 答え 回答"}}]}\r\n\r' +
    'data: {"choices":[{"delta":{"content":"!"}}]}\n\r\n' +
    "data:  [DONE]";
  const bytes = new TextEncoder().encode(text);
  let width = 1;
  useStream(t, bytes, () => width);
  await connect();
  for (; width <= bytes.length; width++) {
    const observed = [];
    await streamChat(
      {},
      new AbortController().signal,
      () => observed.push("accepted"),
      (delta) => observed.push(delta),
    );
    assert.deepEqual(
      observed,
      ["accepted", "Answer 答え 回答", "!"],
      `chunk width ${width}`,
    );
  }
});

test("chat preserves structured backend errors in multiline frames", async (t) => {
  const bytes = new TextEncoder().encode(
    'data: {"error":\rdata: {"code":"engine_busy","message":"Busy"}}\r\r',
  );
  useStream(t, bytes, () => 1);
  await connect();
  await assert.rejects(
    streamChat(
      {},
      new AbortController().signal,
      () => {},
      () => assert.fail("Unexpected delta"),
    ),
    (error) =>
      error instanceof StudioResponseError && error.code === "engine_busy",
  );
});

for (const readFailure of [false, true]) {
  test(readFailure ? "chat reports a body failure after a finish reason" : "chat reports EOF without completion", async (t) => {
    const choice = { delta: { content: "42" }, ...(readFailure ? { finish_reason: "stop" } : {}) };
    const bytes = new TextEncoder().encode(`data: ${JSON.stringify({ choices: [choice] })}\n\n`);
    useStream(t, bytes, () => bytes.length, readFailure);
    await connect();
    const deltas = [];
    await assert.rejects(
      streamChat({}, new AbortController().signal, () => {}, (delta) => deltas.push(delta)),
      (error) => error instanceof StudioResponseError && error.code === "inference_interrupted",
    );
    assert.deepEqual(deltas, ["42"]);
  });
}

test("chat accepts a finish reason on clean EOF without a DONE marker", async (t) => {
  const bytes = new TextEncoder().encode(
    'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"length"}]}',
  );
  useStream(t, bytes, () => 2);
  await connect();
  const deltas = [];
  await streamChat({}, new AbortController().signal, () => {}, (delta) => deltas.push(delta));
  assert.deepEqual(deltas, ["42"]);
});

test("an explicit caller cancellation remains an AbortError", async (t) => {
  const bytes = new TextEncoder().encode('data: {"choices":[{"delta":{"content":"42"}}]}\n\n');
  useStream(t, bytes, () => bytes.length);
  await connect();
  const controller = new AbortController();
  await assert.rejects(
    streamChat({}, controller.signal, () => {}, () => controller.abort()),
    { name: "AbortError" },
  );
});
