# AIDOT Model Checker

**Open a TensorFlow Lite model in your browser and see which layers the AIDOT RISC‑V AI instruction speeds up,
with a rough estimate of the gain.**

**Try it:** https://efajtahamidrifat.github.io/aidot-model-checker/

Your model file never leaves your computer. The page reads the `.tflite` file with JavaScript in your browser and
uploads nothing. There is no server, no account and no tracking.

![Result for the TensorFlow Lite Micro speech model](docs/screenshot.png)

## What it shows

For each layer of your model:

- the layer type (convolution, depthwise convolution, fully‑connected, …) and its shape
- how many multiply‑adds it does per inference, and its share of the total
- whether AIDOT speeds it up today, whether that is planned, or whether it stays on the CPU

For the whole model:

- an estimated speed‑up today, and once the planned layers are ready
- the share of the multiply‑adds AIDOT can take


## Limited by (roofline)

Each layer with multiply-adds also shows whether it is limited by the AI unit ("compute") or by memory ("memory"),
from a simple roofline: AIDOT peaks at 16 multiply-adds per cycle and a 64-bit bus moves 8 bytes per cycle, so a
layer needs at least 2 multiply-adds per byte it reads or writes (shown in brackets) to keep the unit busy. Example:
the micro_speech depthwise layer is compute-limited (48 per byte); its final fully-connected layer is
memory-limited (0.8 per byte). This is an estimate from tensor sizes, not a measurement.

## What AIDOT is

[AIDOT](https://efajtahamidrifat.github.io/xgrow/) is a small AI unit that plugs into a RISC‑V CPU through the
standard CORE‑V eXtension Interface. One AIDOT16 instruction does sixteen multiply‑adds of 4‑bit weights and 8‑bit
inputs. AIDOT is licensed IP; this checker is free and open source.

## How the estimate works

1. The checker reads the layers and tensor shapes from your file (the TFLite FlatBuffers format) and counts the
   multiply‑adds in each layer.
2. It decides what AIDOT can do with each layer:

   | Layer | 8‑bit (int8) | 16‑bit | float |
   |---|---|---|---|
   | Fully‑connected | **Faster today** (measured) | stays on CPU | quantize first |
   | Convolution, depthwise convolution | **Faster today** (measured) | stays on CPU | quantize first |
   | Batch matmul, transposed convolution | planned | stays on CPU | quantize first |
   | Everything else | runs on the CPU as before | | |

3. It applies results from cycle‑accurate RTL simulation of the 64‑bit CVA6 RISC‑V core with AIDOT, in cycles per
   multiply‑add:

   | Layer | TFLite Micro reference | AIDOT kernel, identical outputs |
   |---|---|---|
   | Fully‑connected (256 → 64) | about 12.5 | about 1.7 |
   | Convolution (8×8×16, 3×3 → 16) | about 11.3 | about 2.4 |
   | Depthwise (micro_speech layer) | about 19.3 | about 5.3 |

   Layers without multiply‑adds cost about 4 cycles per output
   value, and every layer has 300 cycles of setup, the same with or without AIDOT. All numbers are in
   [`src/estimate.js`](src/estimate.js).

**This is a first estimate for planning, not a measurement of your model.** For real numbers,
[request a free benchmark](https://github.com/EfajTahamidRifat/xgrow/issues/new?template=benchmark.yml) or email
efajtahamid@gmail.com.

## Run it yourself

No build step and no dependencies.

```sh
git clone https://github.com/EfajTahamidRifat/aidot-model-checker.git
cd aidot-model-checker
python3 -m http.server 8000      # then open http://localhost:8000
npm test                         # Node 18 or newer
```

## Code layout

| File | What it does |
|---|---|
| `src/flatbuffer.js` | Minimal read‑only FlatBuffers reader |
| `src/tflite.js` | Reads operators, tensors and shapes from a `.tflite` file |
| `src/ops.js` | TFLite operator and tensor type names |
| `src/macs.js` | Counts multiply‑adds per layer from tensor shapes |
| `src/estimate.js` | Decides what AIDOT can do with each layer and estimates the gain |
| `src/app.js` | The browser page |
| `test/run.mjs` | Tests on the example models |

## Examples

The `examples/` folder has three small models from
[TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro) (Apache 2.0): `hello_world_int8`,
`micro_speech_quantized` and a 16‑bit convolution from the SEANet tests.

## Licence

Apache 2.0. Copyright 2026 Dewan Efaj Tahamid Rifat. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
