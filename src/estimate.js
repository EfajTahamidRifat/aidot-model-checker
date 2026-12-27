// Decide which layers AIDOT speeds up and estimate the gain.
// The numbers below are public results from cycle-accurate RTL simulation of the 64-bit CVA6 core
// (https://efajtahamidrifat.github.io/xgrow/). They are estimates, not measurements of your model.
// Copyright 2026 Dewan Efaj Tahamid Rifat. Apache-2.0.

import { countMacs, outputElements } from './macs.js';

export const ASSUMPTIONS = {
  // TFLM reference int8 fully-connected (256 -> 64) on CVA6: 204,272 cycles for 16,384 MACs
  refCyclesPerMac: 204231 / 16384,
  // the same layer with the AIDOT kernel: 30,736 cycles, identical outputs
  aidotCyclesPerMac: 27395 / 16384,
  // TFLM reference int8 CONV_2D (8x8x16, 3x3 -> 16, 147,456 MACs) on CVA6: 1,677,827 cycles
  convRefCyclesPerMac: 1669532 / 147456,
  // the same convolution with the AIDOT kernel: 450,852 cycles, identical outputs
  convAidotCyclesPerMac: 350561 / 147456,
  // TFLM reference int8 DEPTHWISE_CONV_2D (micro_speech layer: 49x40x1, 10x8, x8, 320,000 MACs) on CVA6: 6,171,859 cycles
  dwRefCyclesPerMac: 6171859 / 320000,
  // the same layer with the AIDOT kernel: 1,707,978 cycles, identical outputs
  dwAidotCyclesPerMac: 1707978 / 320000,
  // cost of layers without multiply-adds (reshape, add, softmax, ...): cycles per output value, same with or without AIDOT
  otherCyclesPerValue: 4,
  // fixed cost of calling any layer (setup, loops, requantization tables), same with or without AIDOT
  layerOverheadCycles: 300,
  // simple roofline: the AIDOT unit peaks at 16 multiply-adds per cycle; a 64-bit memory bus moves 8 bytes per cycle
  peakMacsPerCycle: 16,
  memBytesPerCycle: 8,
};

export const STATUS = {
  supported: { label: 'Faster today', note: 'Measured: AIDOT TFLM kernel, outputs identical to TFLM' },
  planned: { label: 'Planned', note: 'AIDOT can run this layer; its TFLM kernel is in development (estimate)' },
  int16: { label: 'Stays on CPU', note: 'AIDOT takes 8-bit inputs; this layer uses 16-bit values' },
  float: { label: 'Quantize first', note: 'Float layer: convert the model to int8 to use AIDOT' },
  none: { label: 'No multiply-adds', note: 'Small cost, runs on the CPU as before' },
  other: { label: 'Stays on CPU', note: 'Not accelerated by AIDOT' },
};

const MAC_OPS = new Set(['CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED', 'BATCH_MATMUL', 'TRANSPOSE_CONV']);

function typeOf(sg, idx) { return idx >= 0 && sg.tensors[idx] ? sg.tensors[idx].type : ''; }

export function classify(sg, op, macs) {
  if (!MAC_OPS.has(op.op) || macs === 0) return 'none';
  const tin = typeOf(sg, op.op === 'TRANSPOSE_CONV' ? op.inputs[2] : op.inputs[0]);
  const tw = typeOf(sg, op.inputs[1]);
  if (tin.startsWith('FLOAT') || tw.startsWith('FLOAT')) return 'float';
  if (tin === 'INT16') return 'int16';
  const int8ish = (t) => t === 'INT8' || t === 'INT4' || t === 'UINT8';
  if (!int8ish(tin) || !int8ish(tw)) return 'other';
  return ['FULLY_CONNECTED', 'CONV_2D', 'DEPTHWISE_CONV_2D'].includes(op.op) ? 'supported' : 'planned';
}

const BYTES = { INT8: 1, UINT8: 1, INT4: 0.5, INT16: 2, INT32: 4, FLOAT16: 2, FLOAT32: 4 };
// Bytes a layer must move at least once: its inputs (activations, weights, bias) and outputs.
function layerBytes(sg, op) {
  const one = (i) => {
    const t = i >= 0 ? sg.tensors[i] : null;
    if (!t) return 0;
    return t.shape.reduce((x, y) => x * Math.max(1, y), 1) * (BYTES[t.type] || 1);
  };
  return [...op.inputs, ...op.outputs].reduce((s, i) => s + one(i), 0);
}

function refRate(op, a) {
  if (op.op === 'CONV_2D') return a.convRefCyclesPerMac;
  if (op.op === 'DEPTHWISE_CONV_2D') return a.dwRefCyclesPerMac;
  return a.refCyclesPerMac;
}

function aidotGain(op, a) {
  if (op.op === 'CONV_2D') return a.convRefCyclesPerMac / a.convAidotCyclesPerMac;
  if (op.op === 'DEPTHWISE_CONV_2D') return a.dwRefCyclesPerMac / a.dwAidotCyclesPerMac;
  return a.refCyclesPerMac / a.aidotCyclesPerMac;
}

// Analyse a parsed model. Returns one row per layer plus totals.
export function analyze(model, a = ASSUMPTIONS) {
  const rows = [];
  for (const sg of model.subgraphs) {
    for (const op of sg.operators) {
      const { macs, detail } = countMacs(sg, op);
      const status = classify(sg, op, macs);
      let base, today, later;
      if (macs > 0) {
        base = macs * refRate(op, a);
        const fast = base / aidotGain(op, a);
        today = status === 'supported' ? fast : base;
        later = status === 'supported' || status === 'planned' ? fast : base;
      } else {
        base = today = later = outputElements(sg, op) * a.otherCyclesPerValue;
      }
      base += a.layerOverheadCycles; today += a.layerOverheadCycles; later += a.layerOverheadCycles;
      const bytes = layerBytes(sg, op);
      // compute time at peak vs time to move the data once: whichever is longer limits the layer
      const bound = macs === 0 ? '' : macs / a.peakMacsPerCycle >= bytes / a.memBytesPerCycle ? 'compute' : 'memory';
      rows.push({ subgraph: sg.index, index: op.index, op: op.op, detail, macs, status, base, today, later, bytes, bound,
                  intensity: bytes ? macs / bytes : 0 });
    }
  }
  const sum = (k) => rows.reduce((s, r) => s + r[k], 0);
  const totalMacs = sum('macs');
  const macsBy = (st) => rows.filter((r) => st.includes(r.status)).reduce((s, r) => s + r.macs, 0);
  const t = { macs: totalMacs, base: sum('base'), today: sum('today'), later: sum('later') };
  return {
    rows,
    totals: {
      ...t,
      shareToday: totalMacs ? macsBy(['supported']) / totalMacs : 0,
      shareLater: totalMacs ? macsBy(['supported', 'planned']) / totalMacs : 0,
      speedupToday: t.today ? t.base / t.today : 1,
      speedupLater: t.later ? t.base / t.later : 1,
    },
  };
}
