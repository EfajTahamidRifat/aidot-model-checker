// Parse a TensorFlow Lite (.tflite) model into plain objects: operators, tensors and shapes.
// Only the fields the checker needs are read. Schema: tensorflow/lite/schema/schema.fbs
// Copyright 2026 Dewan Efaj Tahamid Rifat. Apache-2.0.

import { FlatBuffer } from './flatbuffer.js';
import { opName, TENSOR_TYPES } from './ops.js';

// field indices in the schema tables
const MODEL = { version: 0, operatorCodes: 1, subgraphs: 2, description: 3 };
const OPCODE = { deprecatedBuiltin: 0, customCode: 1, version: 2, builtin: 3 };
const SUBGRAPH = { tensors: 0, inputs: 1, outputs: 2, operators: 3, name: 4 };
const OPERATOR = { opcodeIndex: 0, inputs: 1, outputs: 2 };
const TENSOR = { shape: 0, type: 1, buffer: 2, name: 3 };

export class ModelError extends Error {}

export function parseTflite(bytes) {
  const fb = new FlatBuffer(bytes);
  if (fb.bytes.length < 16) throw new ModelError('The file is too small to be a TensorFlow Lite model.');
  if (fb.identifier() !== 'TFL3') {
    throw new ModelError('This is not a TensorFlow Lite model (.tflite). Convert your model with the TFLite converter first.');
  }
  const m = fb.root();

  const opcodes = m.tables(MODEL.operatorCodes).map((t) => {
    // newer models store the code in builtin_code; older ones in deprecated_builtin_code
    const code = Math.max(t.int32(OPCODE.builtin, 0), t.int8(OPCODE.deprecatedBuiltin, 0));
    const custom = t.string(OPCODE.customCode);
    return { code, name: custom ? `CUSTOM:${custom}` : opName(code), version: t.int32(OPCODE.version, 1) };
  });

  const subgraphs = m.tables(MODEL.subgraphs).map((sg, si) => {
    const tensors = sg.tables(SUBGRAPH.tensors).map((t) => ({
      name: t.string(TENSOR.name),
      shape: t.int32s(TENSOR.shape),
      type: TENSOR_TYPES[t.int8(TENSOR.type, 0)] || `TYPE_${t.int8(TENSOR.type, 0)}`,
      buffer: t.uint32(TENSOR.buffer, 0),
    }));
    const operators = sg.tables(SUBGRAPH.operators).map((o, oi) => {
      const oc = opcodes[o.uint32(OPERATOR.opcodeIndex, 0)] || { code: -1, name: 'UNKNOWN', version: 1 };
      return { index: oi, code: oc.code, op: oc.name, version: oc.version,
               inputs: o.int32s(OPERATOR.inputs), outputs: o.int32s(OPERATOR.outputs) };
    });
    return { index: si, name: sg.string(SUBGRAPH.name) || `subgraph ${si}`, tensors, operators,
             inputs: sg.int32s(SUBGRAPH.inputs), outputs: sg.int32s(SUBGRAPH.outputs) };
  });

  return { version: m.uint32(MODEL.version, 0), description: m.string(MODEL.description), opcodes, subgraphs,
           size: fb.bytes.length };
}
