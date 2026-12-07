import test from "node:test";
import assert from "node:assert/strict";
import { cacheHistory, revisedPrefixHistory, sharedPrefixHistory, verifyCacheMemory } from "./cache-memory-workload.mjs";

test("diverse prefixes retain six historical pairs and keep the identifier out of the last question", () => {
  const prefixes = new Set();
  for (let n = 0; n < 16; n++) {
    const { messages } = cacheHistory(n);
    assert.equal(messages.length, 13);
    assert(!messages.at(-1).content.includes("STRATA-7391"));
    prefixes.add(messages[0].content.split("\n")[0]);
  }
  assert.equal(prefixes.size, 16);
});

test("shared-prefix workload changes the question while preserving the history and cold target", () => {
  for (const [index, language] of ["en", "ja", "zh"].entries()) {
    const cold = sharedPrefixHistory(index, "cold");
    const seed = sharedPrefixHistory(index, "seed");
    const branch = sharedPrefixHistory(index, "branch");
    assert.equal(branch.language, language);
    assert.deepEqual(seed.messages.slice(0, -1), branch.messages.slice(0, -1));
    assert.deepEqual(cold.messages.slice(1), branch.messages.slice(1));
    assert.notEqual(cold.messages[0].content, branch.messages[0].content);
    assert.notEqual(seed.messages.at(-1).content, branch.messages.at(-1).content);
    assert(!branch.messages.at(-1).content.includes(branch.expected));
    assert.equal(cold.expected, branch.expected);
    assert.notEqual(seed.expected, branch.expected);
  }
});

test("revision workload updates only the active record value after the shared archive", () => {
  for (const [index, language] of ["en", "ja", "zh"].entries()) {
    const cold = revisedPrefixHistory(index, "cold");
    const seed = revisedPrefixHistory(index, "seed");
    const branch = revisedPrefixHistory(index, "branch");
    assert.equal(branch.language, language);
    assert.deepEqual(cold.messages.slice(1), branch.messages.slice(1));
    assert.notEqual(cold.messages[0].content, branch.messages[0].content);
    assert.deepEqual(seed.messages.slice(0, -3), branch.messages.slice(0, -3));
    assert.deepEqual(seed.messages.slice(-2), branch.messages.slice(-2));
    assert.equal(seed.messages.at(-3).content.replace(seed.expected, branch.expected), branch.messages.at(-3).content);
    assert.equal(cold.expected, branch.expected);
    const archive = branch.messages.slice(0, -3).map(message => message.content).join("\n");
    assert(archive.includes("CASE-7414") && archive.includes("STRATA-7392"));
    assert(archive.includes("CASE-7415") && archive.includes(seed.expected));
    assert(!archive.includes(branch.expected));
    assert(branch.messages.at(-1).content.includes("CASE-7415"));
    assert(!branch.messages.at(-1).content.includes(branch.expected));
  }
});

function mock(t, { missing = false, capacity = 10 } = {}) {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
  });
  const lru = new Map();
  globalThis.fetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    if (4000 + body.max_tokens > 4096)
      return Response.json(
        { error: { code: "context_length_exceeded" } },
        { status: 422 },
      );
    const id = body.messages[0].content.split("\n")[0];
    const cached = lru.has(id) ? 3999 : 0;
    lru.delete(id);
    lru.set(id, true);
    while (lru.size > capacity) lru.delete(lru.keys().next().value);
    return Response.json({
      choices: [{ message: { content: "STRATA-7391" } }],
      usage: {
        prompt_tokens: 4000,
        ...(missing
          ? {}
          : { prompt_tokens_details: { cached_tokens: cached } }),
      },
    });
  };
}
const run = () =>
  verifyCacheMemory({
    base: "http://127.0.0.1:1",
    context: 4096,
    sampleMemory: async () => ({
      enginePhysicalFootprint: { usedBytes: 7 * 1024 ** 3 },
      systemAvailableBytes: 8 * 1024 ** 3,
    }),
  });

test("reported cold/hot/evicted/reheated counts validate two independent churn cycles and exact boundary", async (t) => {
  mock(t);
  const report = await run();
  assert.equal(report.cases.length, 38);
  assert.equal(report.samples.length, 42);
  assert.equal(report.observedAnchorReuseLosses, 2);
  assert.equal(report.boundary.rejectedTotal, 4097);
});
test("missing reuse accounting cannot be classified as eviction", async (t) => {
  mock(t, { missing: true });
  await assert.rejects(run(), /cache accounting unavailable/);
});
test("a cache large enough to retain the anchor cannot falsely pass eviction verification", async (t) => {
  mock(t, { capacity: 32 });
  await assert.rejects(run(), /remained fully reused/);
});

test("bounded retention may evict the recent history but must preserve answers, reheat and seeded accounting", async (t) => {
  mock(t, { capacity: 1 });
  const report = await verifyCacheMemory({
    base: "http://127.0.0.1:1",
    context: 4096,
    recentReuseRequired: false,
    verifySeeded: true,
    sampleMemory: async () => ({
      enginePhysicalFootprint: { usedBytes: 3 * 1024 ** 3 },
      systemAvailableBytes: 8 * 1024 ** 3,
      kvCache: { retained_bytes: 800 * 1024 ** 2, max_bytes: 1024 ** 3 },
    }),
  });
  assert.equal(report.cases.length, 38);
  assert.equal(report.seededCases.length, 3);
  assert(
    report.cases
      .filter((c) => c.phase.startsWith("recent"))
      .every((c) => c.cachedTokens === 0),
  );
});
