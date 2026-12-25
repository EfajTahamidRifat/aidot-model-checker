// Node test: parse the example models and check layer lists, multiply-add counts and estimates.
// Run: node test/run.mjs
import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { parseTflite, ModelError } from '../src/tflite.js';
import { analyze } from '../src/estimate.js';

const load = (f) => parseTflite(readFileSync(new URL(`../examples/${f}`, import.meta.url)));
let n = 0;
const ok = (name) => { n++; console.log(`ok ${n} - ${name}`); };

{
  const m = load('hello_world_int8.tflite');
  const ops = m.subgraphs[0].operators.map((o) => o.op);
  assert.deepEqual(ops, ['FULLY_CONNECTED', 'FULLY_CONNECTED', 'FULLY_CONNECTED']);
  const r = analyze(m);
  assert.deepEqual(r.rows.map((x) => x.macs), [16, 256, 16]);
  assert.equal(r.totals.shareToday, 1);
  assert.ok(r.totals.speedupToday > 1);
  ok('hello_world: 3 fully-connected layers, 288 multiply-adds, all faster today');
}
{
  const r = analyze(load('micro_speech_quantized.tflite'));
  assert.deepEqual(r.rows.map((x) => x.op), ['RESHAPE', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'SOFTMAX']);
  assert.deepEqual(r.rows.map((x) => x.macs), [0, 320000, 16000, 0]);
  assert.deepEqual(r.rows.map((x) => x.status), ['none', 'planned', 'supported', 'none']);
  assert.ok(r.totals.speedupLater > r.totals.speedupToday);
  ok('micro_speech: depthwise 320,000 + fully-connected 16,000 multiply-adds; depthwise planned');
}
{
  const r = analyze(load('seanet_conv1.tflite'));
  assert.equal(r.rows[0].op, 'CONV_2D');
  assert.equal(r.rows[0].macs, 184320);
  assert.equal(r.rows[0].status, 'int16');
  assert.equal(r.totals.speedupLater, 1);
  ok('seanet conv: 16-bit layer counted (184,320) but stays on the CPU');
}
{
  assert.throws(() => parseTflite(new TextEncoder().encode('not a model, just some text bytes')), ModelError);
  assert.throws(() => parseTflite(new Uint8Array(4)), ModelError);
  ok('rejects files that are not TFLite models');
}
console.log(`\n${n} tests passed`);
