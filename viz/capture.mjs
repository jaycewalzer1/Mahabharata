// Films viz/short.html: asks the page for one frame at a time over the Chrome DevTools protocol and pipes them to ffmpeg.
// usage: node viz/capture.mjs <url> <port> video <out.mp4> [fps]
//        node viz/capture.mjs <url> <port> stills <dir> <t,t,...>
import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
const [url, port, what, out, arg] = process.argv.slice(2);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let tabs;
for (let i = 0; i < 60; i++) { try { tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(250); } }
if (!tabs) throw new Error('no Chrome on port ' + port);
const ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((ok, fail) => { pending.set(++id, m => m.error ? fail(new Error(method + ': ' + m.error.message)) : ok(m.result)); ws.send(JSON.stringify({ id, method, params })); });
const ev = async expression => (await send('Runtime.evaluate', { expression, returnByValue: true })).result.value;
await send('Emulation.setDeviceMetricsOverride', { width: 1080, height: 1920, deviceScaleFactor: 1, mobile: false });
await send('Page.enable'); await send('Page.navigate', { url });
let ready = false;
for (let i = 0; i < 240 && !ready; i++) { await sleep(250); ready = await ev('window.READY'); }
if (ready !== true) throw new Error('page not ready: ' + await ev("document.getElementById('err')?.textContent"));
const err = await ev("document.getElementById('err').textContent");
if (err) console.error(err.trim());
const shot = async t => { await ev(`seek(${t})`); return Buffer.from((await send('Page.captureScreenshot', { format: 'png', optimizeForSpeed: true })).data, 'base64'); };
if (what === 'stills') {
  for (const t of arg.split(',')) writeFileSync(`${out}/t${String(Math.round(t * 10)).padStart(4, '0')}.png`, await shot(+t));
} else {
  const fps = +(arg || 30), n = Math.round(await ev('DURATION') * fps);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
  const closed = new Promise(r => ff.on('close', r));
  for (let i = 0; i < n; i++) {
    if (!ff.stdin.write(await shot(i / fps))) await new Promise(r => ff.stdin.once('drain', r));
    if (i % 150 === 0) console.log(`frame ${i} of ${n}`);
  }
  ff.stdin.end();
  const code = await closed;
  if (code) throw new Error('ffmpeg exited with ' + code);
  console.log(`${n} frames, ${(n / fps).toFixed(1)} s -> ${out}`);
}
await send('Browser.close').catch(() => {});
process.exit(0);
