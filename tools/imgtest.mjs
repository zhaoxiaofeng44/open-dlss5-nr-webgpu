// Runs web/imgtest.html in headless Chrome against a converted model directory and saves the result.
//
//   node tools/imgtest.mjs <model-dir> <out.png> [key=value ...]      e.g. w=512 h=512 x=768 y=320
//
// Prints the head statistics (what the network produced) and writes the composed image.
import { spawn } from 'node:child_process';
import { copyFile, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

const page = resolve(new URL('../web', import.meta.url).pathname);
const port = resolve(new URL('../repo/ports/browser-webgpu', import.meta.url).pathname);
// The page is part of this repository; the port serves whatever lives under its own directory, so it is copied
// into the checkout before the server starts (the checkout itself is not versioned here).
for (const name of ['imgtest.html', 'imgtest.js']) {
  await mkdir(join(port, 'web'), { recursive: true });
  await copyFile(join(page, name), join(port, 'web', name));
}
process.env.NR_WEIGHTS = resolve(process.argv[2]);
process.env.NR_SCENES = resolve(new URL('../test-in', import.meta.url).pathname);
const { startServer } = await import(join(port, 'src/server.js'));
const extra = process.argv.slice(4);
const out = resolve(process.argv[3]);
await mkdir(dirname(out), { recursive: true });

const server = await startServer({ port: 0, onReport: save });
// One profile directory for every run (Chrome leaves ~170 MB in each), removed before and after.
const profile = join(tmpdir(), 'nr-imgtest-profile');
await rm(profile, { recursive: true, force: true }).catch(() => {});
let settled = false;
function save(body) {
  if (settled) return;
  settled = true;
  try {
    const report = JSON.parse(body);
    if (report.error) { console.error('ERROR ' + report.error); return void finish(1); }
    const { png, ...stats } = report;
    console.log(JSON.stringify(stats));
    writeFile(out, Buffer.from(png, 'base64')).then(() => finish(0), (error) => { console.error(error); void finish(1); });
  } catch (error) { console.error(body.slice(0, 2000)); void finish(1); }
}
async function finish(code) {
  browser.kill(); server.close();
  await new Promise((done) => setTimeout(done, 500));
  await rm(profile, { recursive: true, force: true }).catch(() => {});
  process.exit(code);
}
const chrome = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const browser = spawn(chrome, [
  '--headless=new', '--enable-unsafe-webgpu', '--enable-features=Vulkan', `--user-data-dir=${profile}`,
  '--no-first-run', '--disable-extensions', '--window-size=1920,1080',
  `http://localhost:${server.address().port}/web/imgtest.html?report=1&${extra.join('&')}`,
], { stdio: ['ignore', 'ignore', 'ignore'] });
browser.on('exit', (code) => { if (!settled) { console.error(`the page closed without reporting (chrome exit ${code})`); finish(1); } });
setTimeout(() => { if (!settled) { console.error('timed out after 600 s'); finish(1); } }, 600_000).unref();
