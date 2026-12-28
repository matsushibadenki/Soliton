// Isolated Rust gateway, real UI, metadata-only model fixtures. No MLX process or weights required.
import { chromium } from "@playwright/test";
import { spawn } from "node:child_process";
import { once } from "node:events";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const dir = await mkdtemp(join(tmpdir(), "soliton-training-"));
const port = process.env.STUDIO_TEST_PORT || "19365";
const base = "http://127.0.0.1:" + port;
const server = spawn(resolve("target/debug/studio-server"), {
  env: {
    ...process.env,
    STUDIO_PORT: port,
    STUDIO_STATE_PATH: join(dir, "state.json"),
  },
});
let browser;
try {
  await Promise.race([
    once(server.stdout, "data"),
    once(server, "exit").then(() => {
      throw Error("Server exited");
    }),
  ]);
  const session = await fetch(base + "/studio/session", {
    method: "POST",
    headers: { Origin: base },
  });
  const headers = {
    "Content-Type": "application/json",
    "x-studio-token": (await session.json()).token,
  };
  async function api(route, body, status = 200) {
    const response = await fetch(base + "/studio/" + route, {
      headers,
      method: body ? "POST" : "GET",
      body: JSON.stringify(body),
    });
    assert.equal(response.status, status, await response.clone().text());
    return response.json();
  }
  const model = async (type) =>
    writeFile(
      join(dir, "config.json"),
      JSON.stringify({
        model_type: type,
        hidden_size: type === "gemma2" ? 2304 : 1152,
        num_hidden_layers: 26,
        vocab_size: 256000,
        intermediate_size: 9216,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 256,
        quantization:
          type === "gemma2" ? { bits: 4, group_size: 64 } : undefined,
      }),
    );
  const header = Buffer.from(
    JSON.stringify({ test: { dtype: "U8", shape: [2], data_offsets: [0, 2] } }),
  );
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  const weights = Buffer.concat([length, header, Buffer.from([1, 2])]);
  const path = join(dir, "model.safetensors");
  await writeFile(path, weights);
  await writeFile(join(dir, "tokenizer.json"), "{}");
  const { workspace } = await api("knowledge");
  const draft = {
    ...workspace.draft,
    model: dir,
    python: process.execPath,
    name: "Q7",
    source: "QA",
    layers: 2,
    training: [{ prompt: "Beacon?", response: "Amber" }],
    evaluation: workspace.draft.evaluation.map((q, i) => ({
      ...q,
      prompt: "Question " + i,
      expected: "Amber",
    })),
  };
  await api("knowledge", {
    action: "save",
    revision: workspace.revision,
    draft,
  });
  let revision = (await api("knowledge")).workspace.revision;
  await api("action", { action: "workspaceMode", mode: "knowledge" });
  const { settings } = await api("state");
  browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  });
  const errors = [];
  for (const [language, width, label, warning, reason] of [
    ["en", 1280, "Check training", "exceeds the limit", "worker checks"],
    ["ja", 760, "学習前チェック", "上限を超えています", "起動時に確認"],
    ["zh", 390, "训练前检查", "超过上限", "启动时检查"],
  ]) {
    await model("gemma2");
    await api("action", {
      action: "settings",
      settings: { ...settings, language },
    });
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    page.setDefaultTimeout(10000);
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (["error", "warning"].includes(m.type())) errors.push(m.text());
    });
    await page.goto(base);
    assert.equal(page.url(), base + "/");
    assert.equal(await page.title(), "Soliton");
    const panel = page.locator(".training-plan");
    await panel.waitFor();
    if (process.env.STUDIO_SCREEN_DIR)
      await page.screenshot({
        path: join(process.env.STUDIO_SCREEN_DIR, "edit-" + language + ".png"),
      });
    const check = panel.getByRole("button", { name: label, exact: true });
    const run = page.locator('#knowledge-edit button[type="submit"]');
    const limit = panel.locator("input");
    await check.click();
    await panel.locator('[data-reason="qlora"]').first().waitFor();
    assert.equal(await panel.locator("tbody tr").count(), 5);
    assert.equal(await panel.locator("td button").count(), 20);
    assert.equal(
      await panel
        .locator('[data-state="eligible"][data-reason="qlora"]')
        .count(),
      2,
    );
    assert.equal(
      await panel.locator('td:last-child button[data-state="blocked"]').count(),
      5,
    );
    assert(await run.isEnabled());
    await panel.locator('[data-reason="qlora"]').first().click();
    assert(
      (await panel.locator('[role="status"]').innerText()).includes(reason),
    );
    for (const w of [width, 320]) {
      await page.setViewportSize({ width: w, height: 900 });
      assert(
        await panel.evaluate(
          (el) =>
            el.scrollWidth <= el.clientWidth + 1 &&
            el.getBoundingClientRect().right <= innerWidth + 1 &&
            [...el.querySelectorAll("td, th")].every(
              (cell) => cell.scrollWidth <= cell.clientWidth + 1,
            ),
        ),
        language + " width " + w,
      );
      if (process.env.STUDIO_SCREEN_DIR)
        await panel.screenshot({
          path: join(
            process.env.STUDIO_SCREEN_DIR,
            "training-" + language + "-" + w + ".png",
          ),
        });
    }
    await page.setViewportSize({ width, height: 900 });
    await limit.fill("1400");
    await check.click();
    await panel.locator('[data-reason="tokenCheck"]').first().waitFor();
    assert.match(
      await panel.getByRole("note").innerText(),
      { en: /Token counts/, ja: /トークン数/, zh: /词元数/ }[language],
    );
    assert(await run.isEnabled());
    if (process.env.STUDIO_SCREEN_DIR)
      await panel.screenshot({
        path: join(
          process.env.STUDIO_SCREEN_DIR,
          "conditional-" + language + ".png",
        ),
      });
    await limit.fill("1");
    await panel.locator("table").waitFor({ state: "hidden" });
    await check.click();
    await panel.getByRole("alert").waitFor();
    assert((await panel.getByRole("alert").innerText()).includes(warning));
    assert(await run.isDisabled());
    const denied = await api(
      "knowledge",
      { action: "run", revision, draft: { ...draft, memoryLimitMiB: 1 } },
      400,
    );
    assert.equal(denied.error.message, "memory");
    await limit.fill("");
    await model("gemma3_text");
    await check.click();
    await panel.locator('[data-reason="ggufExport"]').waitFor();
    assert(await run.isEnabled());
    assert.equal(await panel.locator('[data-reason="qlora"]').count(), 0);
    const question = page.locator(".knowledge-test-row textarea").first();
    await question.fill("  BEACON?  ");
    await check.click();
    await panel.locator('[data-reason="leakage"]').first().waitFor();
    assert(await run.isDisabled());
    assert.match(
      await panel.getByRole("alert").innerText(),
      { en: /unique/, ja: /重複/, zh: /重复/ }[language],
    );
    await question.fill("Question 0");
    await check.click();
    await panel.locator('[data-reason="lora"]').first().waitFor();
    assert(await run.isEnabled());
    const first = page.locator("#family-training-1");
    const test = (n) => page.locator("#family-evaluation-" + n);
    await first.fill("Q7 A");
    await check.click();
    await panel.locator('[data-reason="familyMissing"]').first().waitFor();
    assert(await run.isDisabled());
    await panel.getByRole("alert").getByRole("button").click();
    assert(await test(1).evaluate((e) => e === document.activeElement));
    const ids = ["Colour", " q7　a ", "Colour", "Math"];
    for (const [i, id] of ids.entries()) await test(i + 1).fill(id);
    await check.click();
    await panel.locator('[data-reason="familyOverlap"]').first().waitFor();
    assert(await run.isDisabled());
    const alert = panel.getByRole("alert");
    assert.match(
      await alert.innerText(),
      { en: /family/, ja: /系列/, zh: /同源/ }[language],
    );
    if (process.env.STUDIO_SCREEN_DIR)
      await alert.screenshot({
        path: join(
          process.env.STUDIO_SCREEN_DIR,
          "overlap-" + language + ".png",
        ),
      });
    await alert.getByRole("button").first().click();
    assert(await first.evaluate((e) => e === document.activeElement));
    await alert.getByRole("button").last().click();
    assert(await test(2).evaluate((e) => e === document.activeElement));
    const blocked = await api(
      "knowledge",
      {
        action: "run",
        revision,
        draft: {
          ...draft,
          training: [{ ...draft.training[0], family: "Q7 A" }],
          evaluation: draft.evaluation.map((r, i) => ({
            ...r,
            family: ids[i],
          })),
        },
      },
      400,
    );
    assert.equal(blocked.error.message, "familyOverlap");
    await test(2).fill("Colour");
    await check.click();
    await panel.locator('[data-reason="lora"]').first().waitFor();
    assert(await run.isEnabled());
    for (const w of [width, 320]) {
      await page.setViewportSize({ width: w, height: 900 });
      for (const kind of ["training", "test"]) {
        const row = page.locator(".knowledge-" + kind + "-row").first();
        assert(
          await row.evaluate(
            (el) =>
              el.scrollWidth <= el.clientWidth + 1 &&
              el.getBoundingClientRect().right <= innerWidth + 1 &&
              [...el.querySelectorAll("input, select, textarea")].every(
                (child) =>
                  child.getBoundingClientRect().right <=
                  el.getBoundingClientRect().right + 1,
              ),
          ),
          language + " " + kind + " " + w,
        );
        if (process.env.STUDIO_SCREEN_DIR)
          await row.screenshot({
            path: join(
              process.env.STUDIO_SCREEN_DIR,
              kind + "-family-" + language + "-" + w + ".png",
            ),
          });
      }
    }
    await page.setViewportSize({ width, height: 900 });
    await writeFile(path, weights.subarray(0, weights.length - 1));
    await check.click();
    await panel.locator('[data-reason="weights"]').first().waitFor();
    assert(await run.isDisabled());
    await writeFile(path, weights);
    await check.click();
    await panel.locator('[data-reason="lora"]').first().waitFor();
    assert(await run.isEnabled());
    assert.equal(await page.locator("vite-error-overlay").count(), 0);
    const snapshot = await api("knowledge");
    assert.equal(snapshot.workspace.revision, revision);
    assert.equal(snapshot.workspace.experiments.length, 0);
    assert.equal(snapshot.busy, false);
    const saved = page.waitForResponse(
      (r) =>
        r.url() === base + "/studio/knowledge" &&
        r.request().method() === "POST" &&
        r.request().postDataJSON()?.action === "save",
    );
    await page
      .locator("#knowledge-edit .knowledge-actions button:has(.lucide-save)")
      .click();
    assert((await saved).ok());
    await page.reload();
    await first.waitFor();
    assert.equal(await first.inputValue(), "Q7 A");
    assert.equal(await test(2).inputValue(), "Colour");
    const updated = (await api("knowledge")).workspace;
    assert.equal(updated.draft.evaluation[3].family, "Math");
    await api("knowledge", {
      action: "save",
      revision: updated.revision,
      draft,
    });
    revision = (await api("knowledge")).workspace.revision;
    console.log(
      "PASS",
      language,
      width,
      "and 320px, five targets, memory refusal, changed source, family isolation, row focus, leakage and recheck",
    );
    await page.close();
  }
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  if (server.exitCode === null) {
    const exit = once(server, "exit");
    server.kill("SIGINT");
    await exit;
  }
  await rm(dir, { recursive: true, force: true });
}
