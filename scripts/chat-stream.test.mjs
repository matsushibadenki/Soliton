import assert from "node:assert/strict";
import { test } from "node:test";

globalThis.window = {};
const { connect, streamChat, StudioResponseError } =
  await import("../src/client.ts");

function useStream(t, bytes, chunkWidth) {
  t.mock.method(globalThis, "fetch", async (path) => {
    if (path === "/studio/session") return Response.json({ token: "fixture" });
    assert.equal(path, "/studio/chat");
    let offset = 0;
    const width = chunkWidth();
    return new Response(
      new ReadableStream({
        pull(controller) {
          if (offset >= bytes.length) {
            controller.close();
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
