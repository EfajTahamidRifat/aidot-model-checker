// Browser front end: read a .tflite file locally, analyse it, show the result. Nothing is uploaded.
// Copyright 2026 Dewan Efaj Tahamid Rifat. Apache-2.0.

import { parseTflite } from './tflite.js';
import { analyze, ASSUMPTIONS, STATUS } from './estimate.js';

const $ = (id) => document.getElementById(id);
const fmt = (n) => Math.round(n).toLocaleString('en-US');
const pct = (x) => `${(100 * x).toFixed(x > 0 && x < 0.01 ? 1 : 0)}%`;
const times = (x) => `${x.toFixed(x < 10 ? 1 : 0)}×`;

function shapeText(sg, op) {
  const t = (i) => (i >= 0 && sg.tensors[i] ? `${sg.tensors[i].type.toLowerCase()} [${sg.tensors[i].shape.join('×')}]` : '');
  return `${t(op.inputs[0])} → ${t(op.outputs[0])}`;
}

function show(name, model) {
  const r = analyze(model);
  const T = r.totals;
  $('error').hidden = true;
  $('model-name').textContent = name;
  $('sp-today').textContent = times(T.speedupToday);
  $('sp-later').textContent = times(T.speedupLater);
  $('share').textContent = pct(T.shareToday);
  $('macs').textContent = fmt(T.macs);
  $('bar-today').style.width = pct(T.shareToday);
  $('bar-later').style.width = pct(Math.max(0, T.shareLater - T.shareToday));

  const tb = $('rows');
  tb.textContent = '';
  for (const row of r.rows) {
    const sg = model.subgraphs[row.subgraph];
    const op = sg.operators[row.index];
    const tr = document.createElement('tr');
    const st = STATUS[row.status];
    const cells = [
      [String(row.index + 1), ''],
      [row.op, 'op'],
      [row.detail || shapeText(sg, op), 'd'],
      [row.macs ? fmt(row.macs) : '–', 'n'],
      [row.macs && T.macs ? pct(row.macs / T.macs) : '', 'n'],
      [row.bound ? `${row.bound} (${row.intensity.toFixed(1)})` : '', 'b'],
    ];
    for (const [text, cls] of cells) {
      const td = document.createElement('td');
      td.textContent = text;
      if (cls) td.className = cls;
      tr.appendChild(td);
    }
    const td = document.createElement('td');
    const pill = document.createElement('span');
    pill.className = `pill ${row.status}`;
    pill.textContent = st.label;
    pill.title = st.note;
    td.appendChild(pill);
    tr.appendChild(td);
    tb.appendChild(tr);
  }

  const hasFloat = r.rows.some((x) => x.status === 'float');
  const hasInt16 = r.rows.some((x) => x.status === 'int16');
  $('tip').textContent = hasFloat
    ? 'This model has float layers. Convert it to int8 with the TFLite converter (full integer quantization) to use AIDOT.'
    : hasInt16
      ? 'Some layers use 16-bit values. AIDOT takes 8-bit inputs, so those layers stay on the CPU.'
      : T.macs === 0 ? 'This model has no multiply-add layers, so AIDOT would not change its speed.' : '';
  $('result').hidden = false;
  $('result').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}

function fail(msg) {
  $('result').hidden = true;
  $('error').textContent = msg;
  $('error').hidden = false;
}

function load(name, buf) {
  try { show(name, parseTflite(new Uint8Array(buf))); }
  catch (e) { fail(e.message || 'This file could not be read as a TensorFlow Lite model.'); }
}

function readFile(f) {
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => load(f.name, rd.result);
  rd.onerror = () => fail('The file could not be read.');
  rd.readAsArrayBuffer(f);
}

const drop = $('drop');
$('pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', (e) => readFile(e.target.files[0]));
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target === drop) $('file').click(); });
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => readFile(e.dataTransfer.files[0]));
document.querySelectorAll('.ex').forEach((b) => b.addEventListener('click', async () => {
  try {
    const res = await fetch(b.dataset.file);
    if (!res.ok) throw new Error();
    load(b.dataset.file.split('/').pop(), await res.arrayBuffer());
  } catch { fail('The example could not be loaded. Open this page from a web server, not as a local file.'); }
}));

const A = ASSUMPTIONS;
const list = [
  `TFLite reference int8 layer: about ${A.refCyclesPerMac.toFixed(1)} cycles per multiply‑add.`,
  `Same layer with AIDOT: about ${A.aidotCyclesPerMac.toFixed(1)} cycles per multiply‑add, identical outputs (fully‑connected, measured).`,
  `Convolution: about ${A.convRefCyclesPerMac.toFixed(1)} cycles per multiply‑add with the TFLite reference, ${A.convAidotCyclesPerMac.toFixed(1)} with AIDOT, identical outputs (measured).`,
  'Batch matmul and transposed convolution: assumed to reach the fully‑connected rate once their TFLM kernels are ready.',
  `Depthwise convolution: about ${A.dwRefCyclesPerMac.toFixed(1)} cycles per multiply‑add with the TFLite reference, ${A.dwAidotCyclesPerMac.toFixed(1)} with AIDOT, identical outputs (micro_speech layer, measured).`,
  `Limited by: a simple roofline. At its peak AIDOT does ${A.peakMacsPerCycle} multiply‑adds per cycle and a 64‑bit memory bus moves ${A.memBytesPerCycle} bytes per cycle, so a layer with fewer than ${(A.peakMacsPerCycle / A.memBytesPerCycle).toFixed(0)} multiply‑adds per byte it must read or write (the number in brackets) is limited by memory, not by the AI unit. Estimate.`,
  `Layers without multiply‑adds: about ${A.otherCyclesPerValue} cycles per output value, plus ${A.layerOverheadCycles} cycles of setup per layer, unchanged by AIDOT.`,
];
for (const t of list) { const li = document.createElement('li'); li.textContent = t; $('assumptions').appendChild(li); }
