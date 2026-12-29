import { createRequire } from 'node:module';
import puppeteer from 'puppeteer-core';

const require = createRequire(import.meta.url);
const axeSource = require('axe-core').source;
const base = process.env.DASH_URL ?? 'http://127.0.0.1:8000';
const edge = process.env.BROWSER_PATH ?? 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

const browser = await puppeteer.launch({ executablePath: edge, headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 900 });
const problems = [];
page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error: ${m.text()}`); });

await page.goto(`${base}/#/interview`, { waitUntil: 'networkidle0' });
await page.waitForSelector('table');
await page.click('button[aria-label="Use patient 3"]');
await page.click('button[type="submit"]');
await page.waitForSelector('#outcome-heading', { timeout: 60000 });
console.log('interview result:', await page.$eval('#outcome-heading', (e) => e.textContent), '| rows:', await page.$$eval('#outcome-heading ~ .table-block tbody tr', (r) => r.length));

await page.type('input[type="text"]', ' (again)');
const askButton = await page.$$('button[type="submit"]');
await askButton[1].click();
await page.waitForSelector('.answer', { timeout: 60000 });
console.log('answer:', await page.$eval('.answer', (e) => e.innerText.split('\n')[0]));
await page.screenshot({ path: 'scripts/shots/flow-interview.png', fullPage: true });
await page.evaluate(axeSource);
const interviewAxe = await page.evaluate(() => globalThis.axe.run(document));
console.log('axe violations after interaction:', interviewAxe.violations.length);

await page.goto(`${base}/#/agent`, { waitUntil: 'networkidle0' });
await page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), { timeout: 60000 });
await page.select('select', '200');
await page.click('button[type="submit"]');
await page.waitForFunction(() => /Held-out patients\s*200/.test(document.body.innerText), { timeout: 60000 });
console.log('agent evaluation re-run with 200 patients: ok');

await page.goto(`${base}/#/llm`, { waitUntil: 'networkidle0' });
await page.click('button[type="submit"]');
await page.waitForSelector('main section:last-of-type figure, main section:last-of-type table', { timeout: 120000 });
console.log('LLM reliability rendered:', await page.$eval('main', (m) => m.innerText.includes('Raw LLM phrasing')));

await page.setViewport({ width: 390, height: 844 });
await page.goto(`${base}/#/overview`, { waitUntil: 'networkidle0' });
console.log('menu hidden on mobile:', await page.$eval('#site-nav', (n) => getComputedStyle(n).display === 'none'));
await page.click('.menu-toggle');
console.log('menu opens:', await page.$eval('#site-nav', (n) => getComputedStyle(n).display !== 'none'), '| aria-expanded =', await page.$eval('.menu-toggle', (b) => b.getAttribute('aria-expanded')));
await page.click('#site-nav a[href="#/summary"]');
await page.waitForFunction(() => document.activeElement?.id === 'page-title', { timeout: 5000 });
console.log('focus moved to the page heading after navigation: ok');

await browser.close();
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'No console or page errors.');
process.exit(problems.length ? 1 : 0);
