// Isolated gateway + production UI. No credentials, models or settings from the user's workspace.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { once } from "node:events";
import { chromium } from "@playwright/test";
import { preferences } from "./ui-helpers.mjs";

const dir = await mkdtemp(join(tmpdir(), "soliton-launch-"));
const port = process.env.STUDIO_TEST_PORT || "19364";
const base = "http://127.0.0.1:" + port;
const server = spawn(resolve("target/debug/studio-server"), {
  env: { ...process.env, STUDIO_PORT: port, STUDIO_STATE_PATH: join(dir, "state.json") },
});
let browser, page;
try {
  await Promise.race([once(server.stdout, "data"), once(server, "exit").then(() => { throw Error("Server exited"); })]);
  const session = await fetch(base + "/studio/session", { method: "POST", headers: { Origin: base } });
  const headers = { "Content-Type": "application/json", "x-studio-token": (await session.json()).token };
  const state = () => fetch(base + "/studio/state", { headers }).then(r => r.json());
  const act = async (action, data = {}) => {
    const response = await fetch(base + "/studio/action", { method: "POST", headers, body: JSON.stringify({action,...data}) });
    assert(response.ok, await response.clone().text());
    return response.json();
  };
  const original = (await state()).settings;
  const config = join(dir, "strata-check.json");
  const vocab = join(dir, "vocab.json");
  await writeFile(config, JSON.stringify({exe: process.execPath, args: [], backend: "metal", tokenizer: dir, model_name: "Fixture"}));
  await mkdir(join(dir, "vllm_apple"));
  await writeFile(join(dir, "vllm_apple/cli.py"), "");
  await writeFile(join(dir, "llama-server"), "");
  await writeFile(join(dir, "config.json"), JSON.stringify({model_type:"gemma2",hidden_size:2304,num_hidden_layers:26}));
  for (const file of ["prefix-cache-http.py","prefix_cache_contract.py","prefix_cache_roundtrip_support.py","prefix_cache_writes.py"]) {
    await writeFile(join(dir, file), "");
  }
  browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
  const errors = [];
  for (const [language, width, fix, refresh] of [
    ["en", 1440, "Go to setting", "Refresh"],
    ["ja", 760, "設定箇所を開く", "再確認"],
    ["zh", 390, "定位到设置项", "重新检查"],
  ]) {
    await act("switchEngine",{engine:"strata"});
    await act("settings",{settings:{...original, language, mock:false, config:"",
      vllm:{...original.vllm,root:"",model:"",executable:""}, photonPython:""}});
    page = await browser.newPage({ viewport: {width, height:900} });
    page.setDefaultTimeout(15000);
    page.on("pageerror", e => errors.push(String(e)));
    page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto(base);
    assert.equal(await page.title(), "Soliton");
    assert.equal(await page.locator("vite-error-overlay").count(), 0);
    await preferences(page, "engine");
    const panel = page.locator(".preferences-dialog .engine");
    const select = panel.locator(".engine-launch-fields select").first();
    const start = panel.locator(".process-buttons button").first();
    const diagnostic = panel.locator(".launch-diagnostic");
    async function check(code) {
      await panel.locator('[data-check="' + code + '"]').waitFor();
      assert(await start.isDisabled(), language + " " + code);
      const label = await diagnostic.innerText();
      assert.match(label, language === "ja" ? /[ぁ-ん]/ : language === "zh" ? /[\u4e00-\u9fff]/ : /[a-z]/);
      assert(await diagnostic.evaluate(el => el.scrollWidth <= el.clientWidth + 1 && el.getBoundingClientRect().right <= innerWidth + 1));
    }
    async function repair(field, value) {
      await diagnostic.getByRole("button",{name:fix}).click();
      const input = panel.locator('[data-launch-field="'+field+'"]');
      assert(await input.evaluate(el => el === document.activeElement), "Expected focus on "+field);
      if (value === undefined) return;
      const saved = page.waitForResponse(r => r.url().endsWith("/studio/action") && r.request().postDataJSON()?.action === "settings");
      await input.fill(value);
      await input.blur();
      assert((await saved).ok());
    }
    async function switchTo(engine) {
      if (await panel.locator(".engine-details[open]").count()) await panel.locator(".engine-details > summary").click();
      await select.selectOption(engine);
    }
    await check("config");
    await writeFile(vocab, "{}");
    await repair("config", config);
    const passed = panel.locator('[data-check="checked"]');
    await passed.waitFor();
    assert(await start.isEnabled());
    const choices = await act("engineChoices");
    await rm(vocab);
    const stale = await fetch(base + "/studio/action", { method:"POST", headers, body:JSON.stringify({
      action:"start",engine:"strata",mock:false,model:config,launchKey:choices.launchKey,
    })});
    assert.equal(stale.status,409);
    assert.equal((await stale.json()).error.code,"model_selection_changed");
    await diagnostic.getByRole("button",{name:refresh}).click();
    await check("config");
    await writeFile(vocab, "{}");
    await diagnostic.getByRole("button",{name:refresh}).click();
    await passed.waitFor();
    assert(await start.isEnabled());
    await switchTo("vllmApple");
    await check("controller");
    await repair("root",dir);
    await check("modelDir");
    await switchTo("mlxPrefix");
    await check("modelDir");
    await repair("model",dir);
    await check("python");
    await repair("python","/usr/bin/false");
    await check("scripts");
    await repair("runtimeDir",dir);
    await check("store");
    await repair("storeExecutable","/usr/bin/false");
    await check("cache");
    await repair("cacheRoot", join(dir,"cache"));
    await check("evidence");
    await repair("evidence");
    await switchTo("lfm3Omni");
    await check("omniRuntime");
    if (process.env.STUDIO_TEST_SCREENSHOTS) await page.screenshot({path:join(process.env.STUDIO_TEST_SCREENSHOTS,"launch-"+language+".png")});
    await repair("runtimeDir",dir);
    await check("gguf");
    assert.equal((await state()).settings.omni.runtimeDir,dir);
    await switchTo("photon");
    await check("python");
    await repair("python","/usr/bin/false");
    await check("mlx");
    const again = page.waitForResponse(r => r.url().endsWith("/studio/action") && r.request().postDataJSON()?.action === "engineChoices");
    await diagnostic.getByRole("button",{name:refresh}).click();
    assert((await again).ok());
    await check("mlx");
    assert.equal((await state()).status, "offline");
    if (process.env.STUDIO_TEST_PHOTON_PYTHON) {
      await repair("python",resolve(process.env.STUDIO_TEST_PHOTON_PYTHON));
      await passed.waitFor({timeout:30000});
      const stop = panel.locator(".process-buttons button").nth(1);
      for (let run = 0; run < 2; run++) {
        const startup = page.waitForResponse(r => r.url().endsWith("/studio/action") && r.request().postDataJSON()?.action === "start", {timeout:60000});
        await start.click();
        const response = await startup;
        assert(response.request().postDataJSON().launchKey);
        assert(response.ok(),await response.text());
        assert.equal((await state()).status, "ready");
        await stop.click();
        await passed.waitFor({timeout:30000});
        assert.equal((await state()).status, "offline");
      }
      console.log("PASS",language,"real Photon reader startup, stop and restart");
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),true);
    console.log("PASS",language,width,"five engines, field focus, partial save, recheck, no accidental launch");
    await page.close();
  }
  assert.deepEqual(errors, []);
} catch(error) {
  if (page && !page.isClosed()) {
    console.error((await page.locator(".preferences-dialog").innerText({timeout:1000}).catch(()=>"")).slice(0,640));
    await page.screenshot({path:join(tmpdir(),"soliton-launch-failure.png")});
  }
  throw error;
} finally {
  await browser?.close();
  if (server.exitCode === null) { const exit = once(server,"exit"); server.kill("SIGINT"); await exit; }
  await rm(dir, {recursive:true, force:true});
}
