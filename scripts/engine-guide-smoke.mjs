import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "@playwright/test";
import { closePreferences, preferences } from "./ui-helpers.mjs";

const dir = await mkdtemp(join(tmpdir(), "soliton-guide-"));
const port = process.env.STUDIO_TEST_PORT || "19358";
const origin = "http://127.0.0.1:" + port;
const server = spawn(resolve("target/debug/studio-server"), {
  env: {
    ...process.env,
    STUDIO_PORT: port,
    STUDIO_STATE_PATH: join(dir, "studio.json"),
  },
});
let browser;
try {
  const fixture = "LFM3-Omni-2B-Q4_K_M.gguf";
  const header = Buffer.alloc(24);
  header.write("GGUF");
  header.writeUInt32LE(3, 4);
  await writeFile(join(dir, fixture), header);
  // Small catalog fixtures exercise model identification without loading weights.
  for (const [folder, model_type, hidden_size] of [
    ["gemma-two", "gemma2", 2304],
    ["gemma-three", "gemma3_text", 1152],
  ]) {
    await mkdir(join(dir, folder));
    await writeFile(
      join(dir, folder, "config.json"),
      JSON.stringify({ model_type, hidden_size, num_hidden_layers: 26 }),
    );
    await writeFile(join(dir, folder, "model.safetensors"), Buffer.alloc(16));
  }
  for (let i = 0; i < 100; i++) {
    if (server.exitCode !== null) throw Error("Isolated server exited");
    if (
      await fetch(origin + "/health")
        .then((r) => r.ok)
        .catch(() => false)
    )
      break;
    await new Promise((r) => setTimeout(r, 50));
  }
  browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  });
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(origin);
  await preferences(page, "engine");
  const pref = page.locator(".preferences-dialog .engine-guide");
  for (const [model, task, expected] of [
    ["Gemma 3 1B IT", "text", "Strata"],
    ["Gemma 2 2B", "text", "MLX SSD"],
    ["photon-long-reading-fp16", "dispatch", "Photon-apple"],
    ["LFM3-Omni-2B", "voice", "LFM3-Omni"],
  ]) {
    await pref.locator("select").first().selectOption(model);
    if (task === "dispatch") {
      assert.equal(await pref.locator("select").last().inputValue(), "dispatch");
      await pref.locator("select").last().selectOption("text");
      assert.equal(await pref.locator(".engine-guide-row").count(), 0);
    }
    await pref.locator("select").last().selectOption(task);
    assert((await pref.innerText()).includes(expected));
  }
  const state = () =>
    page.evaluate(async () => {
      const { token } = await (
        await fetch("/studio/session", { method: "POST" })
      ).json();
      const response = await fetch("/studio/state", {
        headers: { "x-studio-token": token },
      });
      if (!response.ok) throw Error("Could not read server state");
      const { settings, selectedEngine, document } = await response.json();
      return {
        settings,
        selectedEngine,
        conversations: document.conversations,
      };
    });
  const before = await state();
  await pref.locator("select").first().selectOption("Gemma 2 2B");
  assert.equal(await pref.locator(".engine-guide-row").count(), 0);
  await pref.locator("select").first().selectOption("LFM3-Omni-2B");
  const expected = await pref.locator(".engine-guide-row").innerText();
  const gemma = [];
  for (const [folder, model] of [
    ["gemma-two", "Gemma 2 2B"],
    ["gemma-three", "Gemma 3 1B IT"],
  ]) {
    await pref.locator("select").first().selectOption(model);
    await pref.locator("select").last().selectOption("text");
    gemma.push([
      folder,
      await pref.locator(".engine-guide-row").allInnerTexts(),
    ]);
  }
  assert.deepEqual(await state(), before);
  const manual = page.getByRole("combobox", {
    name: /^(Inference engine|推論エンジン|推理引擎)$/,
  });
  for (const engine of ["mlxPrefix", "photon", "vllmApple", before.selectedEngine]) {
    const switched = page.waitForResponse(
      (r) =>
        r.url().endsWith("/studio/action") &&
        r.request().postDataJSON()?.action === "switchEngine",
    );
    await manual.selectOption(engine);
    assert((await switched).ok());
    if (engine === "mlxPrefix") {
      const migration = page.getByRole("button", { name: /4,096.*MLX SSD/ });
      await migration.waitFor();
      assert(await migration.isDisabled(), "An unconfigured 4,096-token profile needs setup");
      assert(await page.getByRole("textbox", { name: /SSD controller folder|SSDコントローラーのフォルダ|SSD 控制器文件夹/ }).isVisible());
      assert(await page.getByRole("textbox", { name: /SSD qualification JSON|SSD資格情報JSON|SSD 验证 JSON/ }).isVisible());
    }
    const snapshot = await state();
    assert.equal(snapshot.selectedEngine, engine);
    assert.deepEqual(snapshot.conversations, before.conversations);
  }

  await page
    .getByRole("button", { name: /^(Local models|ローカルモデル|本地模型)$/ })
    .click();
  const library = page.locator(".model-library-dialog");
  await library
    .getByRole("textbox", {
      name: /Custom folders|ユーザー指定フォルダー|自定义文件夹/,
    })
    .fill(dir);
  await library
    .getByRole("button", { name: /Add folder|フォルダーを追加|添加文件夹/ })
    .click();
  await library
    .locator(".model-file")
    .filter({ hasText: fixture })
    .first()
    .getByRole("button")
    .click();
  const guide = library.locator(".engine-guide");
  await guide.locator("select").selectOption("voice");
  assert.equal(await guide.locator(".engine-guide-row").innerText(), expected);
  for (const [folder, rows] of gemma) {
    await library
      .locator(".model-file")
      .filter({ hasText: join(dir, folder) })
      .first()
      .getByRole("button")
      .click();
    await guide.locator("select").selectOption("text");
    await guide.locator(".engine-guide-row").first().waitFor();
    assert.deepEqual(
      await guide.locator(".engine-guide-row").allInnerTexts(),
      rows,
    );
  }
  const after = await state();
  assert.equal(after.selectedEngine, before.selectedEngine);
  assert.deepEqual(after.conversations, before.conversations);
  assert.equal(after.settings.engine, before.settings.engine);
  await library.getByRole("button", { name: /^(Close|閉じる|关闭)$/ }).click();

  // Configurations in app data and the currently selected external file are both
  // available to the launch selector, including after reloading Preferences.
  const managed = join(dir, "strata-profiles");
  await mkdir(managed);
  await writeFile(join(dir, "vocab.json"), "{}");
  const exe = process.execPath;
  const native = join(dir, "llama-server");
  await writeFile(native, "");
  const qwen = join(managed, "strata-q2_0.json");
  const inkling = join(dir, "inkling.json");
  await writeFile(qwen, JSON.stringify({
    exe, args: [], backend: "metal", tokenizer: dir, model_name: "qwen3.8-flash-next-q2_0",
  }));
  await writeFile(inkling, JSON.stringify({
    exe: native, args: [], backend: "strata-inkling-metal", model: join(dir, fixture),
    model_name: "Inkling 2 Mini AD-IQ3_S",
  }));
  const act = (action, data) => page.evaluate(async ({ action, data }) => {
    const { token } = await (await fetch("/studio/session", { method: "POST" })).json();
    const response = await fetch("/studio/action", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-studio-token": token },
      body: JSON.stringify({ action, ...data }),
    });
    return { status: response.status, body: await response.json() };
  }, { action, data });
  assert.equal((await act("settings", {
    settings: { ...after.settings, config: inkling, mock: false },
  })).status, 200);
  await page.reload();
  await preferences(page, "engine");
  const launchModel = page.getByRole("combobox", { name: /Model to start|起動するモデル|启动模型/ });
  await launchModel.locator(`option[value="${qwen}"]`).waitFor({ state: "attached" });
  assert.equal(await launchModel.inputValue(), inkling);
  await pref.locator("select").first().selectOption("Qwen3.8-Flash-Next");
  assert.equal(await launchModel.inputValue(), inkling);
  const selected = page.waitForResponse((response) =>
    response.request().postDataJSON()?.action === "selectStrataConfig",
  );
  await launchModel.selectOption(qwen);
  assert((await selected).ok());
  await closePreferences(page);
  await preferences(page, "engine");
  await launchModel.locator(`option[value="${inkling}"]`).waitFor({ state: "attached" });
  assert.equal(await launchModel.inputValue(), qwen);
  assert.equal(await pref.locator("select").first().inputValue(), "Qwen3.8-Flash-Next");
  const stale = await act("start", { strataConfig: inkling, mock: false });
  assert.equal(stale.status, 409);
  assert.equal(stale.body.error.code, "model_selection_changed");
  assert.equal((await state()).settings.config, qwen);
  assert.equal(JSON.parse(await readFile(join(dir, "studio.json"), "utf8")).settings.config, qwen);
  assert.deepEqual(errors, []);
  console.log(
    "Profiles match across views. Launch selection persists and rejects a stale start.",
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
