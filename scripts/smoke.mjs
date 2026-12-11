import { preferences, closePreferences, language } from "./ui-helpers.mjs";
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { tmpdir } from "node:os";
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
let expectedChatErrorStatus = 0;
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (message) => {
  if (message.type() === "error" && !(expectedChatErrorStatus && message.text().includes(String(expectedChatErrorStatus)))) errors.push(message.text());
});
const folder = await mkdtemp(join(tmpdir(), "soliton-prompt-folder-"));
try {
  await page.goto(process.env.SOLITON_TEST_URL || "http://127.0.0.1:5180");
  await language(page, "English");
  await preferences(page, "engine");
  await page
    .getByRole("button", { name: "Start", exact: true })
    .waitFor({ state: "visible" });
  await closePreferences(page);
  await page.getByRole("button", { name: "New conversation" }).click();
  await page.waitForFunction(
    () =>
      !document.querySelector('button[aria-label="New conversation"]').disabled,
  );
  await page.screenshot({ path: "/tmp/soliton-desktop.png" });
  assert.equal(await page.title(), "Soliton");
  await preferences(page, "engine");
  await page.getByText("Advanced settings", { exact: true }).click();
  await page
    .getByRole("textbox", { name: "Python path", exact: true })
    .fill(process.env.STUDIO_TEST_PYTHON || "python3");
  await page.getByRole("checkbox", { name: "Test engine" }).check();
  await page.getByRole("button", { name: "Start", exact: true }).click();
  await page.waitForFunction(
    () => document.querySelector(".statusbar .status")?.textContent === "Ready",
    { timeout: 30000 },
  );
  await closePreferences(page);
  const pdfPage = await browser.newPage();
  await pdfPage.setContent("<p>PDF reference code 9735.</p>");
  const pdf = await pdfPage.pdf();
  await pdfPage.close();
  async function attachmentPicker(label) {
    await page.getByRole("menuitem", { name: "Attachments", exact: true }).click();
    const picker = page.waitForEvent("filechooser");
    await page.getByRole("menuitem", { name: label, exact: true }).click();
    return picker;
  }
  await (await attachmentPicker("Choose files")).setFiles([
      {
        name: "keep.md",
        mimeType: "text/markdown",
        buffer: Buffer.from("Handoff code 7429"),
      },
      { name: "reference.pdf", mimeType: "application/pdf", buffer: pdf },
      {
        name: "remove.txt",
        mimeType: "text/plain",
        buffer: Buffer.from("This must stay local"),
      },
    ]);
  await page.getByRole("button", { name: "Remove file · remove.txt" }).click();
  await writeFile(join(folder, "chosen.txt"), "Folder reference 8316");
  await writeFile(join(folder, "excluded.txt"), "Never include this text");
  await (await attachmentPicker("Choose folder")).setFiles(folder);
  const listing = page.getByRole("region", { name: "Choose folder" });
  const chosen = listing.getByRole("checkbox", { name: /chosen\.txt$/ });
  assert.equal(await chosen.isChecked(), false);
  await chosen.check();
  await listing.getByRole("button", { name: "Attach selected (1)" }).click();
  await listing.waitFor({ state: "hidden" });
  const prompt = page.getByRole("textbox", { name: "Type a message…" });
  await prompt.fill("Hello Strata");
  const budgetButton = page.getByRole("button", { name: "Check token budget" });
  assert.equal(await budgetButton.count(), 0);
  // Simulate an exact-count-capable engine for the UI portion of the smoke.
  await page.route("**/studio/state", async (route) => {
    const response = await route.fetch();
    const state = await response.json();
    state.settings.engine = "mlxPrefix";
    await route.fulfill({ response, json: state });
  });
  let previewPayload;
  await page.route("**/studio/chat/budget", async (route) => {
    previewPayload = route.request().postDataJSON();
    await route.fulfill({
      json: {
        inputTokens: null,
        outputTokens: 128,
        context: 512,
        fits: false,
      },
    });
  });
  await budgetButton.click();
  await page.getByText("Over limit", { exact: false }).waitFor();
  assert.match(
    await page.locator(".chat-budget output").innerText(),
    /Reserved output 128 · Context 512/,
  );
  assert.match(previewPayload.content, /PDF reference code 9735\./);
  assert.match(previewPayload.content, /Handoff code 7429/);
  assert.match(previewPayload.content, /Folder reference 8316/);
  assert.doesNotMatch(previewPayload.content, /Never include this text/);
  await prompt.fill("Changed draft");
  await page
    .getByText("Over limit", { exact: false })
    .waitFor({ state: "hidden" });
  await page.unroute("**/studio/state");
  await page.unroute("**/studio/chat/budget");
  await budgetButton.waitFor({ state: "hidden" });
  await prompt.fill("Hello Strata");
  await prompt.press("Enter");
  assert.equal(await prompt.inputValue(), "Hello Strata\n");
  await prompt.dispatchEvent("keydown", { key: "Enter", metaKey: true, isComposing: true, keyCode: 229 });
  await prompt.press("Shift+Enter");
  assert.equal(await prompt.inputValue(), "Hello Strata\n\n");
  await prompt.press("Meta+Enter");
  await page.waitForFunction(
    () =>
      document.querySelector(".message.assistant p")?.textContent.length > 5,
  );
  await page
    .getByRole("button", { name: "New conversation" })
    .waitFor({ state: "visible" });
  await page.waitForFunction(
    () =>
      !document.querySelector('button[aria-label="New conversation"]').disabled,
  );
  const conn = await page.evaluate(async () =>
    fetch("/studio/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }).then((r) => r.json()),
  );
  const headers = {
    "Content-Type": "application/json",
    "x-studio-token": conn.token,
  };
  const shared = await fetch(
    (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") + "/studio/state",
    {
      headers,
    },
  ).then((r) => r.json());
  assert.equal(shared.document.messages.length, 2);
  assert.equal(
    shared.document.messages[0].content,
    `Hello Strata\n\n--- "keep.md" ---\nHandoff code 7429\n\n--- "reference.pdf" ---\nPDF reference code 9735.\n\n--- "${basename(folder)}/chosen.txt" ---\nFolder reference 8316`,
  );
  assert.equal(
    shared.document.messages[1].content,
    "Hello from the mock engine.",
  );
  assert.equal(shared.document.generating, false);

  const stateUrl = (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") + "/studio/state";
  const revisionHeaders = { ...headers, "x-studio-messages-revision": shared.document.messagesRevision };
  const unchanged = await fetch(stateUrl, { headers: revisionHeaders }).then(r => r.json());
  assert.equal(unchanged.document.messages, undefined);
  assert.equal(unchanged.document.messagesRevision, shared.document.messagesRevision);
  assert.equal(unchanged.status, "ready");

  // Rust owns the transcript. A follow-up only needs its conversation ID and new turn.
  const settingsWrites = [];
  const trackSettings = (request) => {
    if (new URL(request.url()).pathname === "/studio/action" && request.postDataJSON()?.action === "settings") {
      settingsWrites.push(request.url());
    }
  };
  page.on("request", trackSettings);
  await page.route("**/studio/chat", async (route) => {
    const response = await route.fetch();
    const raw = await response.text();
    assert(response.ok(), raw);
    const events = raw
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => {
        const data = line.slice(5).trim();
        // Deliver the same frames with mixed line endings and split JSON data fields.
        return data.startsWith("{")
          ? `data: {\rdata: ${data.slice(1)}\r\n\n`
          : `data: ${data}\r\r`;
      });
    await route.fulfill({ contentType: "text/event-stream", body: events.join("") });
  });
  await prompt.fill("Follow-up");
  const sent = page.waitForRequest(request => new URL(request.url()).pathname === "/studio/chat");
  await prompt.press("Meta+Enter");
  const payload = (await sent).postDataJSON();
  assert.equal(payload.conversationId, shared.document.conversations.activeId);
  assert.deepEqual(payload.messages, [{ role: "user", content: "Follow-up" }]);
  await page.waitForFunction(() => document.querySelectorAll('.message.assistant [data-request-status="completed"]').length === 2);
  assert.equal(await page.getByRole("alert").count(), 0);
  await page.unroute("**/studio/chat");
  page.off("request", trackSettings);
  assert.equal(settingsWrites.length, 0);
  assert.equal(await page.locator(".message.user").count(), 2);

  const changed = await fetch(stateUrl, { headers: revisionHeaders }).then(r => r.json());
  assert.notEqual(changed.document.messagesRevision, shared.document.messagesRevision);
  assert.equal(changed.document.messages.length, 4);

  let errorCode;
  await page.route("**/studio/chat", (route) => {
    if (errorCode === "inference_interrupted") {
      const frame = JSON.stringify({ choices: [{ delta: { content: "Partial response" } }] });
      return route.fulfill({ contentType: "text/event-stream", body: `data: ${frame}\n\n` });
    }
    const body = JSON.stringify({ error: { code: errorCode, message: "Changed server wording" } });
    return expectedChatErrorStatus
      ? route.fulfill({ status: expectedChatErrorStatus, contentType: "application/json", body })
      : route.fulfill({ contentType: "text/event-stream", body: `data: ${body}\n\n` });
  });
  for (const [locale, overflow, unavailable, interrupted, template, changed, generating] of [
    ["English", /Lower the output token limit/, /restart the inference engine/, /The response was interrupted/, /Start a new conversation or choose a compatible model/, /Review the current conversation/, /Wait for the current generation/],
    ["日本語", /出力トークン上限を下げる/, /推論エンジンを停止して起動し直して/, /応答が途中で中断/, /新しい会話を始めるか、対応するモデル/, /現在の会話を確認してから/, /処理が終わってから/],
    ["简体中文", /降低输出令牌上限/, /重新启动推理引擎/, /回复中途断开/, /开始新对话或选择兼容的模型/, /确认当前对话后/, /请等待当前生成/],
  ]) {
    await language(page, locale);
    await closePreferences(page);
    const composer = page.locator(".composer textarea");
    for (const [code, guidance, status] of [
      ["context_length_exceeded", overflow, 0],
      ["tokenization_unavailable", unavailable, 0],
      ["inference_interrupted", interrupted, 0],
      ["chat_template_rejected", template, 422],
      ["conversation_changed", changed, 409],
      ["generation_in_progress", generating, 409],
    ]) {
      errorCode = code;
      expectedChatErrorStatus = status;
      await composer.fill("Retry fixture");
      await composer.press("Meta+Enter");
      await page.getByRole("alert").filter({ hasText: guidance }).waitFor();
      await page.waitForFunction(() => document.querySelectorAll(".message.user").length === 2);
      assert.equal(await composer.inputValue(), status ? "Retry fixture" : "");
    }
  }
  expectedChatErrorStatus = 0;
  await page.locator(".composer textarea").fill("");
  await page.unroute("**/studio/chat");
  await language(page, "English");
  await closePreferences(page);

  const models = await fetch(
    (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") + "/v1/models",
    {
      headers,
    },
  ).then((r) => r.json());
  assert(models.data.length > 0);
  const anthropic = await fetch(
    (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") + "/v1/messages",
    {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: models.data[0].id,
        max_tokens: 32,
        messages: [{ role: "user", content: "Hello" }],
      }),
    },
  );
  assert.equal(anthropic.status, 200);
  assert((await anthropic.json()).content.length > 0);
  const streamed = await fetch(
    (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") +
      "/v1/chat/completions",
    {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: models.data[0].id,
        max_tokens: 32,
        stream: true,
        messages: [{ role: "user", content: "Hello" }],
      }),
    },
  );
  assert.equal(streamed.status, 200);
  assert((await streamed.text()).includes("[DONE]"));
  assert.equal(
    (
      await fetch(
        (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") +
          "/studio/state",
      )
    ).status,
    401,
  );
  assert.equal(
    (
      await fetch(
        (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") +
          "/v1/models",
      )
    ).status,
    401,
  );
  assert.equal(
    (
      await fetch(
        (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") +
          "/studio/session",
        {
          method: "POST",
          headers: { Origin: "https://example.com" },
        },
      )
    ).status,
    403,
  );
  await page.screenshot({ path: "/tmp/soliton-chat.png" });
  await preferences(page, "engine");
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await page.waitForFunction(
    () =>
      document.querySelector(".statusbar .status")?.textContent === "Offline",
  );
  assert.equal(
    (
      await fetch(
        (process.env.SOLITON_TEST_API || "http://127.0.0.1:8080") +
          "/v1/models",
        { headers },
      )
    ).status,
    503,
  );
  await closePreferences(page);
  await page.getByRole("button", { name: "New conversation" }).click();
  await page.locator("#mode-roundtable").click();
  await page.getByRole("button", { name: "New discussion" }).click();
  await page.getByLabel("Discussion title").fill("Composer shortcut");
  await page.getByRole("button", { name: "Create discussion" }).click();
  const comment = page.getByRole("textbox", { name: "Your message" });
  await comment.fill("Roundtable keyboard check");
  await comment.press("Enter");
  await comment.press("Shift+Enter");
  await comment.dispatchEvent("keydown", { key: "Enter", metaKey: true, isComposing: true, keyCode: 229 });
  assert.equal(await comment.inputValue(), "Roundtable keyboard check\n\n");
  await comment.press("Meta+Enter");
  await page.locator(".roundtable-transcript").getByText("Roundtable keyboard check", { exact: true }).waitFor();
  assert.equal(await comment.inputValue(), "");
  await page.locator("#mode-inference").click();
  await language(page, "简体中文");
  await closePreferences(page);
  await page.getByText("从这里开始推理。", { exact: true }).waitFor();
  await language(page, "日本語");
  await closePreferences(page);
  await page.getByText("推論を、ここから。", { exact: true }).waitFor();
  for (const width of [320, 375, 414, 768, 1440, 1536]) {
    await page.setViewportSize({ width, height: width === 1536 ? 1024 : 960 });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      "Overflow at " + width,
    );
    const boxes = await page
      .locator("input,textarea,button")
      .evaluateAll((es) =>
        es
          .filter((e) => e.getBoundingClientRect().width > 0)
          .map((e) => {
            const b = e.getBoundingClientRect();
            return { left: b.left, right: b.right };
          }),
      );
    assert(
      boxes.every((b) => b.left >= 0 && b.right <= width),
      "Control clipping at " + width,
    );
    if (width === 1536)
      await page.screenshot({ path: "/tmp/soliton-native-size.png" });
    if (width === 375)
      await page.screenshot({
        path: "/tmp/soliton-mobile.png",
        fullPage: true,
      });
  }
  assert.deepEqual(errors, []);
  console.log(
    "PASS: UI lifecycle, streamed chat, OpenAI models/SSE, Anthropic, auth, offline 503, three languages, six viewport widths, no runtime errors.",
  );
} finally {
  await browser.close();
  await rm(folder, { recursive: true, force: true });
}
