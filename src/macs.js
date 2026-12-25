// Count the multiply-adds (MACs) each layer does, from tensor shapes alone.
// Copyright 2026 Dewan Efaj Tahamid Rifat. Apache-2.0.

const prod = (a) => a.reduce((x, y) => x * y, 1);

function shapeOf(sg, idx) {
  if (idx === undefined || idx < 0) return null;
  const t = sg.tensors[idx];
  return t ? t.shape : null;
}

// Returns { macs, detail } for one operator, or { macs: 0 } when the layer does no multiply-adds.
export function countMacs(sg, op) {
  const out = shapeOf(sg, op.outputs[0]);
  const outN = out ? prod(out) : 0;
  switch (op.op) {
    case 'CONV_2D': {
      // filter [Cout, Kh, Kw, Cin]; output [N, Ho, Wo, Cout]
      const f = shapeOf(sg, op.inputs[1]);
      if (!f || f.length !== 4 || !out) break;
      return { macs: outN * f[1] * f[2] * f[3], detail: `${f[1]}×${f[2]} kernel, ${f[3]} → ${f[0]} channels` };
    }
    case 'DEPTHWISE_CONV_2D': {
      // filter [1, Kh, Kw, Cout]; each output value uses one Kh×Kw window
      const f = shapeOf(sg, op.inputs[1]);
      if (!f || f.length !== 4 || !out) break;
      return { macs: outN * f[1] * f[2], detail: `${f[1]}×${f[2]} depthwise, ${f[3]} channels` };
    }
    case 'FULLY_CONNECTED': {
      // weights [Cout, Cin]
      const w = shapeOf(sg, op.inputs[1]);
      if (!w || w.length !== 2 || !out) break;
      return { macs: outN * w[1], detail: `${w[1]} inputs → ${w[0]} outputs` };
    }
    case 'BATCH_MATMUL': {
      // A [..., M, K] × B [..., K, N]: each output value is a K-long dot product
      const a = shapeOf(sg, op.inputs[0]);
      if (!a || a.length < 2 || !out) break;
      const k = a[a.length - 1];
      return { macs: outN * k, detail: `inner size ${k}` };
    }
    case 'TRANSPOSE_CONV': {
      // inputs: output_shape, weights [Cout, Kh, Kw, Cin], input [N, Hi, Wi, Cin]
      const w = shapeOf(sg, op.inputs[1]);
      const x = shapeOf(sg, op.inputs[2]);
      if (!w || w.length !== 4 || !x) break;
      return { macs: prod(x) * w[0] * w[1] * w[2], detail: `${w[1]}×${w[2]} transposed, ${w[3]} → ${w[0]} channels` };
    }
    default:
      break;
  }
  return { macs: 0, detail: '' };
}

// number of values an operator writes (used to estimate the cost of non-MAC layers)
export function outputElements(sg, op) {
  return op.outputs.reduce((s, i) => {
    const sh = shapeOf(sg, i);
    return s + (sh ? prod(sh) : 0);
  }, 0);
}
