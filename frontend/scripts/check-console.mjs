// Run against a local ARGUS console and a dedicated Chromium DevTools session.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';

const base = process.env.ARGUS_CONSOLE ?? 'http://127.0.0.1:4173';
const cdp = process.env.ARGUS_CHROMIUM ?? 'http://127.0.0.1:9229';
const screenshot = process.argv[2];
const real = process.env.ARGUS_EXPECT_REAL === '1';
const read = (url) => fetch(url).then((response) => {
  if (!response.ok) throw new Error(url + ' returned HTTP ' + response.status);
  return response.json();
}).catch((error) => { throw new Error('Cannot read ' + url, { cause: error }); });
const health = await read(base + '/api/health');
assert.equal(health.model_loaded, true);
const overview = await read(base + '/api/overview');
assert.equal(overview.fixture, !real, 'Browser source differs from the intended dataset');
if (real) {
  assert.equal(overview.source, 'elliptic');
  assert.equal(overview.analyzed_records, 203769);
  assert.ok(!screenshot || !screenshot.startsWith('docs/'), 'Keep real-data captures under artifacts');
}
const targets = await read(cdp + '/json/list');
const target = targets.find((candidate) => candidate.type === 'page' && candidate.url === 'about:blank');
assert.ok(target, 'Open a blank page in the dedicated Chromium debugging session');
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve, { once: true });
  ws.addEventListener('error', reject, { once: true });
});
let counter = 0;
const pending = new Map();
ws.addEventListener('message', (event) => {
  const message = JSON.parse(event.data);
  const call = pending.get(message.id);
  if (!call) return;
  pending.delete(message.id);
  if (message.error) call.reject(new Error(message.error.message));
  else call.resolve(message.result);
});

function command(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++counter;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const result = await command('Runtime.evaluate', { expression, returnByValue: true });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? 'Browser evaluation failed');
  return result.result.value;
}

async function waitFor(condition) {
  const end = Date.now() + 15000;
  while (Date.now() < end) {
    if (await evaluate(condition)) return;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error('Browser condition timed out: ' + condition);
}

async function click(name) {
  const literal = JSON.stringify(name);
  await evaluate('Array.from(document.querySelectorAll("button")).find((b) => b.textContent.trim() === ' + literal + ').click()');
}

async function capture(path) {
  const page = await command('Page.captureScreenshot', { format: 'png' });
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, Buffer.from(page.data, 'base64'));
}

function field(selector, value) {
  return evaluate('(() => { const el = document.querySelector(' + JSON.stringify(selector) + '); ' +
    'Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value").set.call(el, ' +
    JSON.stringify(value) + '); el.dispatchEvent(new Event("input", { bubbles: true })); })()');
}

try {
  await command('Emulation.setDeviceMetricsOverride', { width: 1440, height: 950, deviceScaleFactor: 1, mobile: false });
  await command('Page.navigate', { url: base });
  await waitFor('document.body.innerText.includes("Observed through") && document.body.innerText.includes("Snapshot 49")');
  await waitFor('document.querySelector(".activity-chart .recharts-area") !== null');
  if (screenshot) await capture(screenshot);
  await click('Flagged');
  await waitFor('document.querySelector(".activity-chart").getAttribute("aria-label").startsWith("flagged")');
  await evaluate('(() => { const select = document.querySelector(".window-selector select"); ' +
    'select.value = "heldout"; select.dispatchEvent(new Event("change", {bubbles:true})); })()');
  await waitFor('document.querySelectorAll(".risk-cell").length === 15');
  await command('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await waitFor('window.innerWidth === 390 && document.documentElement.scrollWidth <= 390');
  await command('Emulation.setDeviceMetricsOverride', { width: 1440, height: 950, deviceScaleFactor: 1, mobile: false });
  await click('Investigation queue');
  await waitFor('document.querySelector("table tbody tr button") !== null');
  const first = await evaluate('document.querySelector("table tbody tr button").textContent.trim()');
  await click(first);
  await waitFor('document.querySelector("textarea") !== null');
  if (!real) {
    await field('textarea', 'Automated synthetic fixture review');
    await click('Save review');
    await waitFor('document.querySelector(".review")?.innerText.includes("Automated synthetic fixture review")');
  }
  await click('Network explorer');
  await click('Load transaction');
  await waitFor('document.querySelectorAll(".node").length >= 2');
  await click('Show model evidence');
  const method = real ? 'incident-edge deletion' : 'training-mean replacement';
  await waitFor('document.body.innerText.includes(' + JSON.stringify(method) + ')');
  if (screenshot) await capture(join(dirname(screenshot), real ? 'elliptic-network.png' : 'fixture-network.png'));
  await click('Transaction analysis');
  await click('Load transaction');
  await waitFor('document.body.innerText.includes("Predictive entropy")');
  await click('Model lab');
  await waitFor('document.body.innerText.includes("Confusion matrix")');
  if (process.env.ARGUS_EXPECT_BENCHMARK === '1') {
    await waitFor('document.body.innerText.includes("Recorded model comparison")');
  }
  if (process.env.ARGUS_EXPECT_RETROSPECTIVE === '1') {
    await waitFor('document.body.innerText.includes("Retrospective model comparison")');
  }
  await click('Drift monitoring');
  await waitFor('document.body.innerText.includes("Candidate decisions")');
  if (process.env.ARGUS_EXPECT_WORKFLOWS === '1') {
    await click('Investigation queue');
    await waitFor('document.querySelector("table tbody tr button") !== null');
    await click(first);
    await waitFor('document.body.innerText.includes("Export investigation JSON")');
    await click('Data and batches');
    await waitFor('document.body.innerText.includes("IBM AML dataset upload")');
    await evaluate('(() => { const picker = document.querySelector("input[type=file]"); ' +
      'const file = new File([' + JSON.stringify('transaction_id\n' + first + '\n999999999999\n') +
      '], "batch.csv", {type:"text/csv"}); const transfer = new DataTransfer(); ' +
      'transfer.items.add(file); picker.files = transfer.files; ' +
      'picker.dispatchEvent(new Event("change", {bubbles:true})); })()');
    await click('Score batch');
    await waitFor('document.body.innerText.includes("1 scored · 1 unavailable")');
    await waitFor('document.body.innerText.includes("Download batch CSV")');
  }
  if (process.env.ARGUS_EXPECT_IBM === '1') {
    await click('Data and batches');
    await waitFor('document.body.innerText.includes("IBM AML batch investigation")');
    const rows = ['Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering'];
    for (let i = 0; i < 60; i += 1) {
      const amount = i === 59 ? 1000000 : i + 1;
      rows.push('2022/09/01 00:' + String(i).padStart(2, '0') + ',001,A,002,B,' +
        amount + ',US Dollar,' + amount + ',US Dollar,Cheque,0');
    }
    await evaluate('(() => { const picker = Array.from(document.querySelectorAll("input[type=file]")).at(-1); ' +
      'const file = new File([' + JSON.stringify(rows.join(String.fromCharCode(10))) +
      '], "synthetic-workflow.csv", {type:"text/csv"}); const transfer = new DataTransfer(); ' +
      'transfer.items.add(file); picker.files = transfer.files; ' +
      'picker.dispatchEvent(new Event("change", {bubbles:true})); })()');
    const previousCount = await evaluate('Array.from(document.querySelectorAll("select")).at(-2).options.length');
    await click('Validate and stage');
    await waitFor('Array.from(document.querySelectorAll("select")).at(-2).options.length > ' + previousCount);
    await waitFor('Array.from(document.querySelectorAll("select")).slice(-2).every(s => s.options.length > 1)');
    await evaluate('Array.from(document.querySelectorAll("select")).slice(-2).forEach(s => { ' +
      's.selectedIndex = 1; s.dispatchEvent(new Event("change", {bubbles:true})); })');
    await click('Analyze dataset');
    await waitFor('document.body.innerText.includes("Export investigation PDF")');
    await click('60');
    await waitFor('document.querySelectorAll(".node").length === 2');
    await evaluate('document.querySelector(".node").click()');
    await waitFor('document.body.innerText.includes("Show all accounts")');
    await evaluate('Array.from(document.querySelectorAll("h2")).find(el => el.textContent.includes("IBM AML batch")).scrollIntoView()');
    if (screenshot) await capture(join(dirname(screenshot), 'ibm-batch-account-graph.png'));
    await command('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await waitFor('window.innerWidth === 390 && document.documentElement.scrollWidth <= 390');
    if (screenshot) await capture(join(dirname(screenshot), 'ibm-batch-account-mobile.png'));
    await command('Emulation.setDeviceMetricsOverride', { width: 1440, height: 950, deviceScaleFactor: 1, mobile: false });
    console.log('IBM AML browser workflow verified with a local trained checkpoint and synthetic upload.');
  }
  if (process.env.ARGUS_WALLET) {
    const address = process.env.ARGUS_WALLET;
    await click('Entity analysis');
    await waitFor('document.body.innerText.includes("Elliptic++ wallet analysis") && document.querySelector("select")?.options.length === 4');
    await field('input[autocomplete="off"]', address);
    await click('Inspect wallet');
    await waitFor('document.body.innerText.includes("Observed transaction relationships") && document.body.innerText.includes("Model temporal-sage-17")');
    if (screenshot) await capture(join(dirname(screenshot), 'elliptic-plus-wallet.png'));
    await command('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await waitFor('window.innerWidth === 390 && document.documentElement.scrollWidth <= 390');
    if (screenshot) await capture(join(dirname(screenshot), 'elliptic-plus-wallet-mobile.png'));
    await command('Emulation.setDeviceMetricsOverride', { width: 1440, height: 950, deviceScaleFactor: 1, mobile: false });
    console.log('Elliptic++ held-out wallet inspection verified in Chromium.');
  }
  await field('#global-search', first);
  await evaluate('document.querySelector(".top-search").requestSubmit()');
  await waitFor('document.querySelector("h1")?.textContent === "Transaction analysis" && ' +
    'document.body.innerText.includes("Predictive entropy")');
  console.log(real ? 'Real Elliptic browser workflow verified (read-only investigation).' :
    'Browser fixture verified: overview, review persistence, graph expansion, evidence, prediction, lab, and drift.');
} finally {
  ws.close();
}
