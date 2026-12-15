import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, writeFile, truncate, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "@playwright/test";
import { closePreferences, language, preferences } from "./ui-helpers.mjs";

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
  const key = Buffer.from("general.architecture");
  const header = Buffer.alloc(24 + 8 + key.length + 4 + 8 + 4);
  header.write("GGUF");
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(1n, 16);
  header.writeBigUInt64LE(BigInt(key.length), 24);
  key.copy(header, 32);
  header.writeUInt32LE(8, 32 + key.length);
  header.writeBigUInt64LE(4n, 36 + key.length);
  header.write("lfm3", 44 + key.length);
  await writeFile(join(dir, fixture), header);
  await truncate(join(dir, fixture), 1_099_630_080);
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
  assert.equal(await page.title(), "Soliton");
  if (process.env.STUDIO_TEST_WIDTH) await page.setViewportSize({width:Number(process.env.STUDIO_TEST_WIDTH), height:900});
  if (process.env.STUDIO_TEST_LANGUAGE) await language(page, process.env.STUDIO_TEST_LANGUAGE);
  await preferences(page, "engine");
  const pref = page.locator(".preferences-dialog .engine-guide");
  assert.equal(await pref.locator("select").count(), 1, "Only the task is browsable independently");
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
  const manual = page.getByRole("combobox", {
    name: /^(Inference engine|推論エンジン|推理引擎)$/,
  });
  const hint = page.locator("#preferences-engine-model-hint");
  await hint.waitFor();
  assert.equal(await manual.getAttribute("aria-describedby"), "preferences-engine-model-hint");
  const hints = new Set([await hint.innerText()]);
  const anchors = page.locator(".preferences-dialog .process-buttons button, .preferences-dialog .engine-launch-fields :is(select, output), .preferences-dialog .engine-details > summary");
  const positions = () => anchors.evaluateAll(items => items.map(el => {
    const {x,y,width,height} = el.getBoundingClientRect();
    return [x,y,width,height].map(Math.round);
  }));
  const baseline = await positions();
  assert.equal(baseline.length, 6);
  for (const engine of ["mlxPrefix", "photon", "vllmApple", "lfm3Omni", before.selectedEngine]) {
    const switched = page.waitForResponse(
      (r) =>
        r.url().endsWith("/studio/action") &&
        r.request().postDataJSON()?.action === "switchEngine",
    );
    await manual.selectOption(engine);
    assert((await switched).ok());
    await page.waitForFunction(engine => document.querySelector(".preferences-dialog .engine-launch-fields select")?.value === engine, engine);
    hints.add(await hint.innerText());
    assert.equal(await hint.evaluate((element) => {
      const text = document.createRange();
      text.selectNodeContents(element);
      return text.getClientRects().length;
    }), 1, "Model selection guidance wraps for " + engine);
    assert.deepEqual(await positions(), baseline, "Launch controls moved for " + engine);
    if (engine === "photon" && process.env.STUDIO_TEST_SCREENSHOT) {
      await page.screenshot({path:process.env.STUDIO_TEST_SCREENSHOT});
    }
    if (engine === "mlxPrefix") {
      await page.locator(".preferences-dialog .engine-details > summary").click();
      const migration = page.getByRole("button", { name: /4,096.*MLX SSD/ });
      await migration.waitFor();
      assert(await migration.isDisabled(), "An unconfigured 4,096-token profile needs setup");
      assert(await page.getByRole("textbox", { name: /SSD controller folder|SSDコントローラーのフォルダ|SSD 控制器文件夹/ }).isVisible());
      assert(await page.getByRole("textbox", { name: /SSD qualification JSON|SSD資格情報JSON|SSD 验证 JSON/ }).isVisible());
      await page.locator(".preferences-dialog .engine-details > summary").click();
    }
    if (engine === "photon" || engine === "mlxPrefix" || engine === "vllmApple") {
      // This fixture has no configured MLX, SSD or Photon interpreter.
      await page.waitForFunction(() => document.querySelector(".preferences-dialog .engine-guide select")?.disabled);
      if (engine === "photon") assert.equal(await page.locator(".preferences-dialog output").filter({hasText:"photon-long-reading-fp16"}).count(), 1);
    }
    const snapshot = await state();
    assert.equal(snapshot.selectedEngine, engine);
    assert.deepEqual(snapshot.conversations, before.conversations);
  }

  assert.equal(hints.size, 5, "Each engine provides distinct model selection guidance");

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
  assert.match(await guide.locator(".engine-guide-row").innerText(), /LFM3-Omni/);
  for (const [folder, engines] of [["gemma-two", ["MLX SSD", "vLLM-Apple"]], ["gemma-three", ["Strata", "vLLM-Apple"]]]) {
    await library
      .locator(".model-file")
      .filter({ hasText: join(dir, folder) })
      .first()
      .getByRole("button")
      .click();
    await guide.locator("select").selectOption("text");
    await guide.locator(".engine-guide-row").first().waitFor();
    const labels = await guide.locator(".engine-guide-row").allTextContents();
    for (const engine of engines) assert(labels.some(label => label.includes(engine)));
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

  const qwen = join(managed, "strata-q2_0.json");
  const gemmaConfig = join(dir, "gemma.json");
  await writeFile(qwen, JSON.stringify({
    exe, args: [], backend: "metal", tokenizer: dir, model_name: "qwen3.8-flash-next-q2_0",
  }));
  await writeFile(gemmaConfig, JSON.stringify({
    exe, args: [], backend: "strata-gemma3-metal", model: join(dir, "gemma-three/model.safetensors"),
    model_name: "GEMMA3-1B",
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
  assert.equal((await act("switchEngine", {engine:"photon"})).status, 200);
  const unsupported = await act("start", {engine:"photon", model:"Qwen3.8-Flash-Next"});
  assert.equal(unsupported.status, 400);
  assert.equal(unsupported.body.error.code, "photon_model_unsupported");
  const changed = await act("start", {engine:"strata", model:qwen, mock:false});
  assert.equal(changed.status, 409);
  assert.equal(changed.body.error.code, "model_selection_changed");
  assert.equal((await act("switchEngine", {engine:before.selectedEngine})).status, 200);
  assert.equal((await act("settings", {
    settings: { ...after.settings, config: gemmaConfig, mock: false },
  })).status, 200);
  await page.reload();
  await preferences(page, "engine");
  const launchModel = page.getByRole("combobox", { name: /Model to start|起動するモデル|启动模型/ });
  await launchModel.locator(`option[value="${qwen}"]`).waitFor({ state: "attached" });
  assert.equal(await launchModel.inputValue(), gemmaConfig);
  assert.equal(await pref.locator('option[value="Qwen3.8-Flash-Next"]').count(), 0);
  const selected = page.waitForResponse((response) =>
    response.request().postDataJSON()?.action === "selectStrataConfig",
  );
  await launchModel.selectOption(qwen);
  assert((await selected).ok());
  await closePreferences(page);
  await preferences(page, "engine");
  await launchModel.locator(`option[value="${gemmaConfig}"]`).waitFor({ state: "attached" });
  assert.equal(await launchModel.inputValue(), qwen);
  assert.match(await pref.locator(".engine-guide-row").first().innerText(), /Strata/);
  const stale = await act("start", { strataConfig: gemmaConfig, mock: false });
  assert.equal(stale.status, 409);
  assert.equal(stale.body.error.code, "model_selection_changed");
  assert.equal((await state()).settings.config, qwen);
  assert.equal(JSON.parse(await readFile(join(dir, "studio.json"), "utf8")).settings.config, qwen);
  // A saved choice whose weights disappear must not reappear as a fallback option.
  await writeFile(qwen, JSON.stringify({exe, args:["--native", join(dir, "missing.gguf")],
    backend:"metal", tokenizer:dir, model_name:"qwen3.8-flash-next-q2_0"}));
  await page.reload();
  await preferences(page, "engine");
  await launchModel.locator(`option[value="${gemmaConfig}"]`).waitFor({state:"attached"});
  assert.equal(await launchModel.inputValue(), "");
  assert.equal(await launchModel.locator(`option[value="${qwen}"]`).count(), 0);
  assert.equal((await act("selectStrataConfig", {config:qwen})).status, 400);
  assert.equal(await page.locator("vite-error-overlay").count(), 0);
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
