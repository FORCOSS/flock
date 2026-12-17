"use strict";
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { resolve } = require("node:path");
const { pathToFileURL } = require("node:url");

async function smoke() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 930 }, offline: true });
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    await page.goto(pathToFileURL(resolve(__dirname, "..", process.argv[2] ?? "index.html")).href);
    const click = (id) => page.locator("#" + id).click();
    const text = (id) => page.locator("#" + id).innerText();
    const close = () => page.keyboard.press("Escape");
    const canvas = () => page.locator("#meadow").evaluate((el) => el.toDataURL());
    const csv = async () => {
      const file = page.waitForEvent("download");
      await click("download");
      const download = await file;
      const body = await readFile(await download.path(), "utf8");
      await download.delete();
      return body;
    };
    assert.equal(await text("day"), "Day 20");
    assert.equal(await text("total"), "63");
    assert.match(await page.locator('link[rel="icon"]').getAttribute("href"), /^data:image\/svg\+xml/);
    const first = await csv();
    assert.equal(first.split("\r\n").length, 22);
    await click("labButton");
    assert.match(await text("longTitle"), /91–100/);
    const before = await page.locator("#longRanks .rank b:first-of-type").allTextContents();
    assert.equal(before.length, 5);
    await click("monteCarlo");
    await page.waitForFunction(() => !document.querySelector("#monteCarlo").disabled);
    assert.equal(await page.locator("#mcResult .mcRow").count(), 5);
    assert.match(await text("mcResult"), /25-seed win %/i);
    await click("shortTab");
    assert.match(await text("observed"), /Retaliator led/);
    assert.match(await text("trajectory"), /Closest group/);
    await click("pairTab");
    await click("compare");
    assert.match(await text("comparison"), /Day 21.*observed/);
    await close();
    await click("replay");
    await click("labButton");
    await click("finish");
    assert.equal(await text("day"), "Day 100");
    assert.match(await text("longResult"), /Bourgeois led/);
    assert.deepEqual(await page.locator("#longRanks .rank b:first-of-type").allTextContents(), before);
    await close();
    await click("replay");
    await click("labButton");
    await click("shortTab");
    assert.match(await text("observed"), /Complete day 20/);
    assert.match(await text("predictions"), /–/);
    await close();
    await page.reload();
    const scene = await canvas();
    assert.ok(scene.length > 40000);
    await click("zoomIn");
    assert.ok(scene !== (await canvas()));
    await click("zoomOut");
    await page.mouse.move(455, 340);
    await page.mouse.down();
    await page.mouse.move(610, 340, { steps: 4 });
    await page.mouse.up();
    assert.ok(scene !== (await canvas()));
    await click("home");
    assert.ok(scene === (await canvas()), "Camera reset must restore the original scene");
    const doveRow = page.locator('#rows .row[data-strategy="Dove"]');
    assert.equal(await doveRow.getAttribute("role"), "button");
    assert.equal(await doveRow.getAttribute("tabindex"), "0");
    assert.equal(await doveRow.getAttribute("aria-pressed"), "false");
    await doveRow.click();
    assert.equal(await doveRow.getAttribute("aria-pressed"), "true");
    assert.ok(scene !== (await canvas()), "Strategy filter must highlight/dim meadow");
    await doveRow.click();
    assert.equal(await doveRow.getAttribute("aria-pressed"), "false");
    assert.ok(scene === (await canvas()), "Clearing filter must restore original scene");
    await click("expand");
    assert.equal(await page.locator("#panel").isVisible(), false);
    await close();
    assert.equal(await page.locator("#panel").isVisible(), true);
    await click("replay");
    for (let i = 0; i < 20; i++) await click("step");
    assert.equal(await csv(), first);
    await page.getByText("Share", { exact: true }).click();
    await page.locator("#graph").press("ArrowLeft");
    assert.match(await text("chartTip"), /Day 19.*%/s);
    await page.getByText("Traits", { exact: true }).click();
    assert.equal(await page.locator("#traitLegend").isVisible(), true);
    assert.match(await text("traitLegend"), /Size.*Speed/s);
    await page.locator("#graph").press("ArrowLeft");
    assert.match(await text("chartTip"), /Day 19.*Size.*Speed/s);
    await doveRow.click();
    assert.match(await text("traitLegend"), /Dove size.*Dove speed/s);
    await page.locator("#graph").press("ArrowLeft");
    assert.match(await text("chartTip"), /Day 19.*Dove size.*Dove speed/s);
    await doveRow.click();
    await page.getByText("Count", { exact: true }).click();
    await click("guideButton");
    assert.equal(await page.locator("#rules .rule").count(), 5);
    await click("low");
    assert.equal(await text("total"), "25");
    await click("guideButton");
    await click("high");
    assert.equal(await text("total"), "21");
    await click("experiment");
    await page.fill("#days", "80");
    await page.click("#evolution summary");
    await page.fill("#threshold", "2.25");
    await page.fill("#mutation", "0.05");
    await page.click("#evolution summary");
    await page.fill("#seed", "-1");
    await click("restart");
    assert.equal(await text("day"), "Day 20");
    await click("dice");
    assert.ok(Number(await page.inputValue("#seed")) >= 0);
    for (const [key, val] of Object.entries({ population: 2, resources: 1, value: 2, cost: 6, seed: 7 }))
      await page.fill("#" + key, String(val));
    await click("choose");
    const strategies = page.locator("#options input");
    for (let i = 0; i < 5; i++) await strategies.nth(i).uncheck();
    assert.ok(await page.isDisabled("#saveMix"));
    await strategies.nth(1).check();
    await click("saveMix");
    await page.waitForFunction(() => document.querySelector("#mixInfo").textContent.startsWith("1 of"));
    await click("restart");
    assert.equal(await text("day"), "Day 0");
    assert.equal(await text("total"), "2");
    await click("labButton");
    assert.match(await text("longTitle"), /71–80/);
    assert.match(await text("scope"), /Below the training range/);
    await close();
    await click("step");
    await click("details");
    assert.match(await text("reportContent"), /Fights · 1/);
    assert.match(await text("reportContent"), /-6/);
    assert.match(await text("reportContent"), /Notable encounters/);
    await close();
    assert.match(await csv(), /1,2,0,2,0,0,0,7,2,1,2,6,equal,Hawk/);
    assert.match(await csv(), /0.05,2000,80,2.25/);
    await page.locator('[data-speed="4"]').click();
    await click("play");
    await page.waitForFunction(() => document.querySelector("#day").textContent !== "Day 1");
    await click("play");
    const day = await text("day");
    await page.waitForTimeout(500);
    assert.equal(await text("day"), day);
    assert.equal(await text("state"), "Paused");
    await click("experiment");
    await page.selectOption("#preset", "expensive");
    assert.equal(await page.inputValue("#population"), "40");
    assert.equal(await page.inputValue("#cost"), "6");
    assert.equal(await page.inputValue("#seed"), "5");
    assert.match(await text("restart"), /Apply & restart/);
    await click("shareLink");
    await page.waitForFunction(
      () => document.querySelector("#shareStatus").textContent === "Link copied",
    );
    const checkOverflow = async (label) => {
      for (const width of [320, 390, 768, 910, 1280]) {
        await page.setViewportSize({ width, height: 800 });
        assert.ok(
          await page.evaluate(
            () =>
              document.documentElement.scrollWidth <= innerWidth &&
              [...document.querySelectorAll(".transport,.camera,#panel")].every((el) => {
                const rect = el.getBoundingClientRect();
                return rect.left >= 0 && rect.right <= innerWidth && el.scrollWidth <= el.clientWidth + 1;
              }),
          ),
          "Overflow at " + width + " (" + label + ")",
        );
      }
    };
    await checkOverflow("experiment");
    await click("restart");
    await page.getByText("Traits", { exact: true }).click();
    await checkOverflow("overview-traits");
    await page.getByText("Count", { exact: true }).click();
    await page.setViewportSize({ width: 390, height: 844 });
    await click("experiment");
    await click("defaults");
    await page.locator("#populationRange").press("Home");
    await page.locator("#resourcesRange").press("Home");
    await click("restart");
    assert.equal(await text("total"), "1");
    await click("step");
    await click("labButton");
    assert.ok(await page.locator("#lab").evaluate((el) => el.clientWidth >= el.scrollWidth));
    await close();
    await click("reportButton");
    assert.match(await text("reportContent"), /Solo visits · 1/);
    await close();
    await click("experiment");
    await page.selectOption("#preset", "expensive");
    await click("restart");
    await page.evaluate(() => document.activeElement?.blur());
    await page.keyboard.press(".");
    assert.equal(await text("day"), "Day 1");
    await page.keyboard.press("ArrowRight");
    assert.equal(await text("day"), "Day 2");
    await page.locator('[data-speed="1"]').click();
    await page.keyboard.press(" ");
    assert.equal(await text("state"), "Running");
    await page.waitForTimeout(550);
    await page.keyboard.press(" ");
    assert.equal(await text("state"), "Paused");
    await page.keyboard.press("r");
    assert.equal(await text("day"), "Day 0");
    const baseUrl = pathToFileURL(resolve(__dirname, "..", process.argv[2] ?? "index.html")).href;
    const queryPage = await browser.newPage({ viewport: { width: 1280, height: 800 }, offline: true });
    queryPage.on("pageerror", (e) => errors.push(e.message));
    queryPage.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    await queryPage.goto(
      baseUrl + "?pop=40&res=20&v=2&c=6&seed=5&days=100&mix=equal&enabled=Dove,Hawk",
    );
    assert.equal(await queryPage.locator("#day").innerText(), "Day 0");
    assert.equal(await queryPage.locator("#total").innerText(), "40");
    await queryPage.goto(baseUrl + "?pop=bad&v=999&enabled=NotReal");
    assert.equal(await queryPage.locator("#day").innerText(), "Day 0");
    assert.equal(await queryPage.locator("#total").innerText(), "50");
    await queryPage.close();
    assert.deepEqual(errors, []);
    console.log("Offline UI checks passed in " + browser.version());
  } finally {
    await browser.close();
  }
}
smoke().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
