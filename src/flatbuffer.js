// Minimal read-only FlatBuffers reader: just enough to walk a TensorFlow Lite model.
// FlatBuffers format: https://flatbuffers.dev/internals/
// Copyright 2026 Dewan Efaj Tahamid Rifat. Apache-2.0.

export class FlatBuffer {
  constructor(bytes) {
    this.bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength);
  }

  u8(p) { return this.view.getUint8(p); }
  i8(p) { return this.view.getInt8(p); }
  u16(p) { return this.view.getUint16(p, true); }
  i32(p) { return this.view.getInt32(p, true); }
  u32(p) { return this.view.getUint32(p, true); }

  // 4-character file identifier stored after the root offset (e.g. "TFL3")
  identifier() {
    if (this.bytes.length < 8) return '';
    return String.fromCharCode(...this.bytes.subarray(4, 8));
  }

  root() { return new Table(this, this.u32(0)); }
}

export class Table {
  constructor(fb, pos) {
    this.fb = fb;
    this.pos = pos;
    this.vt = pos - fb.i32(pos);           // vtable position
    this.vtSize = fb.u16(this.vt);
  }

  // byte offset of field `i` inside the table, or 0 if absent
  off(i) {
    const at = 4 + 2 * i;
    return at < this.vtSize ? this.fb.u16(this.vt + at) : 0;
  }

  has(i) { return this.off(i) !== 0; }

  int8(i, dflt = 0) { const o = this.off(i); return o ? this.fb.i8(this.pos + o) : dflt; }
  uint8(i, dflt = 0) { const o = this.off(i); return o ? this.fb.u8(this.pos + o) : dflt; }
  int32(i, dflt = 0) { const o = this.off(i); return o ? this.fb.i32(this.pos + o) : dflt; }
  uint32(i, dflt = 0) { const o = this.off(i); return o ? this.fb.u32(this.pos + o) : dflt; }

  // follow an offset field to its target position
  target(i) {
    const o = this.off(i);
    if (!o) return 0;
    const p = this.pos + o;
    return p + this.fb.u32(p);
  }

  table(i) { const t = this.target(i); return t ? new Table(this.fb, t) : null; }

  string(i) {
    const t = this.target(i);
    if (!t) return '';
    const n = this.fb.u32(t);
    return new TextDecoder().decode(this.fb.bytes.subarray(t + 4, t + 4 + n));
  }

  vectorLength(i) { const t = this.target(i); return t ? this.fb.u32(t) : 0; }

  // vector of int32 scalars
  int32s(i) {
    const t = this.target(i);
    if (!t) return [];
    const n = this.fb.u32(t), out = new Array(n);
    for (let k = 0; k < n; k++) out[k] = this.fb.i32(t + 4 + 4 * k);
    return out;
  }

  // vector of tables
  tables(i) {
    const t = this.target(i);
    if (!t) return [];
    const n = this.fb.u32(t), out = new Array(n);
    for (let k = 0; k < n; k++) {
      const p = t + 4 + 4 * k;
      out[k] = new Table(this.fb, p + this.fb.u32(p));
    }
    return out;
  }
}
