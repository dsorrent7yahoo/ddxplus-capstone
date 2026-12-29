import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import puppeteer from 'puppeteer-core';

const require = createRequire(import.meta.url);
const axeSource = require('axe-core').source;
const base = process.env.DASH_URL ?? 'http://127.0.0.1:8000';
const edge = process.env.BROWSER_PATH ?? 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const shots = process.env.SHOT_DIR ?? 'scripts/shots';
const pages = ['overview', 'audit', 'tests', 'models', 'agent', 'interview', 'llm', 'summary'];
const sizes = [{ name: 'desktop', width: 1280, height: 900 }, { name: 'mobile', width: 390, height: 844 }];

mkdirSync(shots, { recursive: true });
const browser = await puppeteer.launch({ executablePath: edge, headless: true });
let violations = 0;
for (const size of sizes) {
  for (const page of pages) {
    const tab = await browser.newPage();
    await tab.setViewport({ width: size.width, height: size.height });
    const errors = [];
    tab.on('pageerror', (e) => errors.push(e.message));
    await tab.goto(`${base}/#/${page}`, { waitUntil: 'networkidle0', timeout: 120000 });
    await tab.waitForSelector('h1', { timeout: 120000 });
    await tab.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), { timeout: 120000 });
    await tab.evaluate(axeSource);
    const result = await tab.evaluate(() => globalThis.axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'] }));
    const overflow = await tab.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1);
    await tab.screenshot({ path: `${shots}/${page}-${size.name}.png`, fullPage: true });
    console.log(`${size.name.padEnd(7)} ${page.padEnd(10)} violations: ${result.violations.length}${overflow ? '  HORIZONTAL OVERFLOW' : ''}${errors.length ? `  JS errors: ${errors.join(' | ')}` : ''}`);
    for (const v of result.violations) {
      violations += 1;
      console.log(`   - ${v.id} (${v.impact}): ${v.help}\n     ${v.nodes.slice(0, 3).map((n) => n.target.join(' ')).join(', ')}`);
    }
    await tab.close();
  }
}
await browser.close();
console.log(violations === 0 ? 'No axe violations.' : `${violations} axe violation(s).`);
process.exit(violations === 0 ? 0 : 1);
