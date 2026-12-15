import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "@playwright/test";
import { preferences, closePreferences } from "./ui-helpers.mjs";

// CPU mode uses an isolated PyTorch environment with no MLX installed.
const [python, model] = process.argv.slice(2, 4).map((p) => resolve(p));
const cpu = process.argv[4] === "--cpu";
assert(
  python && model,
  "Usage: node scripts/photon-general-chat-smoke.mjs PYTHON MODEL_DIR [--cpu]",
);
const dir = await mkdtemp(join(tmpdir(), "photon-mlx-"));
const port = process.env.STUDIO_TEST_PORT || "19371";
const base = "http://127.0.0.1:" + port;
const server = spawn(resolve("target/debug/studio-server"), {
  env: {
    ...process.env,
    STUDIO_PORT: port,
    STUDIO_STATE_PATH: join(dir, "state.json"),
  },
  stdio: "ignore",
});
let browser;
try {
  let session;
  for (let i = 0; i < 100 && !session; i++) {
    if (server.exitCode !== null) throw Error("Isolated server exited");
    session = await fetch(base + "/studio/session", {
      method: "POST",
      headers: { Origin: base },
    })
      .then((r) => r.json())
      .catch(() => null);
    if (!session) await new Promise((r) => setTimeout(r, 50));
  }
  const headers = {
    "Content-Type": "application/json",
    "x-studio-token": session.token,
  };
  const post = (path, body) =>
    fetch(base + path, { method: "POST", headers, body: JSON.stringify(body) });
  async function act(action, data = {}) {
    const response = await post("/studio/action", { action, ...data });
    assert(response.ok, await response.clone().text());
    return response.json();
  }
  const state = () =>
    fetch(base + "/studio/state", { headers }).then((r) => r.json());
  await act("switchEngine", { engine: "photon" });
  await act("settings", {
    settings: {
      ...(await state()).settings,
      [cpu ? "photonCpuPython" : "photonPython"]: python,
      photonChatDirectory: model,
    },
  });
  browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  });
  const page = await browser.newPage();
  await page.goto(base);
  await preferences(page, "engine");
  if (cpu) {
    await page.locator(".engine-details > summary").click();
    const runtime = page.locator('.engine-details select').filter({ has: page.locator('option[value="cpu"]') });
    const changed = page.waitForResponse(r => r.request().postDataJSON()?.settings?.photonCpu === true);
    await runtime.selectOption("cpu");
    assert((await changed).ok());
  }
  const picker = page.locator(".engine-launch-fields select").nth(1);
  await picker
    .locator(`option[value="${model}"]`)
    .waitFor({ state: "attached" });
  assert.equal(await picker.inputValue(), "photon-long-reading-fp16");
  const saved = page.waitForResponse(
    (r) => r.request().postDataJSON()?.action === "settings",
  );
  await picker.selectOption(model);
  assert((await saved).ok());
  await closePreferences(page);
  await preferences(page, "engine");
  await picker
    .locator(`option[value="${model}"]`)
    .waitFor({ state: "attached" });
  assert.equal(await picker.inputValue(), model);
  const started = page.waitForResponse(
    (r) => r.request().postDataJSON()?.action === "start",
    { timeout: 130000 },
  );
  await page.locator(".engine .process-buttons .primary").click();
  assert((await started).ok());
  const active = await state();
  assert.equal(active.selectedEngine, "photon");
  assert.equal(active.health.runtime, cpu ? "cpu" : "mlx");
  assert.equal(active.health.model_path, model);
  const alias = active.health.model;
  const conversation = async () =>
    (await state()).document.conversations.activeId;
  const budget = async (text, limit) =>
    (
      await post("/studio/chat/budget", {
        conversationId: await conversation(),
        content: text,
        max_tokens: limit,
      })
    ).json();
  async function chat(text, limit = 128) {
    const preview = await budget(text, limit);
    assert.equal(preview.fits, true);
    const response = await post("/studio/chat", {
      conversationId: await conversation(),
      messages: [{ role: "user", content: text }],
      temperature: 0,
      max_tokens: limit,
      stream: true,
    });
    const raw = await response.text();
    assert(response.ok, raw);
    assert(raw.includes("[DONE]"), raw);
    const chunks = raw
      .split("\n")
      .filter((s) => s.startsWith("data: {"))
      .map((s) => JSON.parse(s.slice(6)));
    const answer = chunks
      .map((chunk) => chunk.choices[0].delta?.content || "")
      .join("");
    const usage = chunks.findLast((chunk) => chunk.usage)?.usage;
    assert.equal(usage?.prompt_tokens, preview.inputTokens);
    console.log(
      JSON.stringify({
        model: alias,
        question: text,
        answer,
        input: preview.inputTokens,
        output: usage.completion_tokens,
      }),
    );
    return answer;
  }
  for (const [question, check, follow, code] of [
    [
      "My project code is FERN-72. Write a Python function named triple that returns three times its argument.",
      /(?=[\s\S]*def triple\()(?=[\s\S]*return [^\n]*\*[^\n]*)/,
      "What was my project code? Reply with the code only.",
      "FERN-72",
    ],
    [
      "資料番号は KIRI-38 です。「水」を英語に訳して、英単語だけで答えてください。",
      /water/i,
      "先ほど伝えた資料番号は何ですか？ 番号だけ答えてください。",
      "KIRI-38",
    ],
    [
      "请记住项目编号 LAN-54。解释冰块放在温暖的房间里为什么会融化。",
      /^(?![\s\S]*[ぁ-ヿ])(?=[\s\S]*(?:热|温度))[\s\S]*$/,
      "上一个问题里的项目编号是什么？只回答编号。",
      "LAN-54",
    ],
  ]) {
    await act("newConversation");
    assert.match(await chat(question), check);
    assert((await chat(follow)).includes(code));
  }
  const q = "Repeat OK.";
  const small = await budget(q, 1);
  const available = small.context - small.inputTokens;
  assert.equal((await budget(q, available)).fits, true);
  assert.equal((await budget(q, available + 1)).fits, false);
  const rejected = await post("/studio/chat", {
    messages: [{ role: "user", content: q }],
    max_tokens: available + 1,
  });
  assert.equal(rejected.status, 422);
  const before = (await state()).document.messages;
  await act("stop");
  await act("settings", {
    settings: { ...(await state()).settings, photonModel: "" },
  });
  await act("start", { engine: "photon", model: "photon-long-reading-fp16" });
  assert.equal((await state()).health.model, "photon-long-reading-fp16");
  assert.deepEqual((await state()).document.messages, before);
  if (cpu) {
    assert.equal((await state()).health.runtime, "cpu");
    await act("newConversation");
    const answer = await post("/studio/chat", {
      messages: [{ role: "user", content: "The final destination is Lima." }],
      max_tokens: 96, stream: true,
    });
    assert.equal(answer.status, 200);
    assert.match(await answer.text(), /Lima/);
  }
  await act("stop");
  console.log(
    "Model selection, six chat turns, exact count, context boundary and reader restoration passed.",
  );
} finally {
  await browser?.close();
  if (server.exitCode === null) {
    const exit = once(server, "exit");
    server.kill("SIGINT");
    await exit;
  }
  await rm(dir, { recursive: true, force: true });
}
