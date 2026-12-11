// Runs the NR network once on a still image and reports the composed result: the harness for a model
// directory whose packing cannot be checked any other way (tools/imgtest.mjs starts it).
//
//   imgtest.html?report=1&image=/scenes/nr-off.png&x=0&y=0&w=512&h=512&seed=1
import { Network } from '../src/network.js';

const query = new URLSearchParams(location.search);
const log = (text) => { document.getElementById('log').textContent += text + '\n'; console.log(text); };
const fail = (error) => {
  const message = String(error?.stack ?? error);
  log('ERROR ' + message);
  if (query.has('report')) fetch('/report', { method: 'POST', body: JSON.stringify({ error: message }) })
    .finally(() => window.close());
};

try {
  const image = await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`cannot load ${query.get('image')}`));
    img.src = query.get('image') ?? '/scenes/nr-off.png';
  });
  const x = +(query.get('x') ?? 0), y = +(query.get('y') ?? 0);
  let width = +(query.get('w') ?? image.width), height = +(query.get('h') ?? image.height);
  const seed = +(query.get('seed') ?? 1);
  const canvas = document.getElementById('c');
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, x, y, width, height, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  const proxy = new Float32Array(width * height * 4);
  for (let i = 0; i < pixels.length; ++i) proxy[i] = pixels[i] / 255;

  const network = await Network.create({
    weights: query.get('weights') ?? '/weights', width, height,
    onProgress: (text) => log(text),
  });
  await network.featuresFromProxy(proxy, {
    proxy: { width, height }, seed, autoMask: query.get('automask') === '1',
    conditioning: { localTone: +(query.get('tone') ?? 1), localStructure: +(query.get('structure') ?? 1),
                    skinStructure: +(query.get('skin') ?? -1), style: +(query.get('style') ?? 0) },
  });
  const started = performance.now();
  await network.run();
  const milliseconds = performance.now() - started;
  const head = await network.readHead();

  // Optional probe: for each label, how the per-row activity depends on the row modulo 4 (a wrong weight
  // that is indexed by window position shows up here long before it is visible in the image).
  const probes = {};
  for (const label of (query.get('probe') ?? '').split(',').filter(Boolean)) {
    const found = network.tensors.byKey.values();
    let tensor, bytes;
    try { ({ tensor, bytes } = await network.readTensorByLabel(label)); }
    catch (error) { log(String(error)); continue; }
    const rows = tensor.rows, channels = tensor.channels;
    const activity = new Float64Array(rows);
    for (let r = 0; r < rows; ++r) {
      let sum = 0;
      for (let c = 0; c < channels; ++c) sum += Math.abs(bytes[r * channels + c] - 128);
      activity[r] = sum / channels;
    }
    const widthRows = tensorWidth(tensor) ?? width;
    const mod = [0, 0, 0, 0];
    for (let r = 0; r < rows; ++r) mod[Math.floor(r / widthRows) % 4] += activity[r] / rows * 4;
    probes[label] = mod.map((v) => +v.toFixed(3));
  }
  function tensorWidth(t) { return Math.round(Math.sqrt(t.rows * (width / height))); }

  // How the demo publishes a pixel: the centered proxy plus the head's residual, back to display codes.
  const out = context.createImageData(width, height);
  let finite = 0, sum = 0, maxAbs = 0, changed = 0;
  for (let i = 0; i < width * height; ++i) {
    for (let c = 0; c < 3; ++c) {
      const residual = head[i * 4 + c];
      if (residual === residual && Math.abs(residual) < 3.4e38) { finite++; sum += Math.abs(residual); maxAbs = Math.max(maxAbs, Math.abs(residual)); }
      const value = Math.min(1, Math.max(0, (proxy[i * 4 + c] - 0.5) + (residual === residual ? residual * 0.03125 : 0) * 8 + 0.5));
      const code = Math.round(value * 255);
      out.data[i * 4 + c] = code;
      if (Math.abs(code - pixels[i * 4 + c]) > 2) changed++;
    }
    out.data[i * 4 + 3] = 255;
  }
  const count = width * height * 3;
  log(`head: finite ${finite}/${count}, mean |residual| ${(sum / count).toFixed(5)}, max ${maxAbs.toFixed(3)}; ` +
      `pixels changed by > 2 codes: ${(100 * changed / count).toFixed(1)}%; ${milliseconds.toFixed(0)} ms`);
  if (!query.has('report')) { context.putImageData(out, 0, 0); }
  else {
    context.putImageData(out, 0, 0);
    fetch('/report', { method: 'POST', body: JSON.stringify({
      probes, labels: query.has('probe') ? [...network.tensors.byKey.values()].map((t) => t.label) : undefined,
      finite, count, meanAbs: sum / count, maxAbs, changedFraction: changed / count, milliseconds,
      png: canvas.toDataURL('image/png').split(',')[1],
    }) }).finally(() => window.close());
  }
} catch (error) { fail(error); }
