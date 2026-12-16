// Byte-level BPE tokenizer, a port of cpuzoo/data/bpe.py (same pre-tokenisation and merge ranks,
// so the browser produces exactly the token ids the model was trained on).
"use strict";

class BPETokenizer {
  constructor(merges) {
    this.rank = new Map();              // "a,b" -> rank
    this.vocab = [];                    // id -> Uint8Array
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    merges.forEach(([a, b], r) => {
      this.rank.set(a + "," + b, r);
      const x = this.vocab[a], y = this.vocab[b], v = new Uint8Array(x.length + y.length);
      v.set(x); v.set(y, x.length);
      this.vocab.push(v);
    });
    // Python's bytes regex: words with an optional leading space, digit runs, punctuation runs,
    // single whitespace bytes. Non-ASCII characters fall in the punctuation class, as their bytes do.
    this.pat = / ?[A-Za-z]+| ?[0-9]+| ?[^ \t\n\r\f\vA-Za-z0-9]+|[ \t\n\r\f\v]/gu;
    this.enc = new TextEncoder();
    this.cache = new Map();
  }

  encodeWord(bytes) {
    const key = bytes.join(",");
    const hit = this.cache.get(key);
    if (hit) return hit;
    let ids = Array.from(bytes);
    while (ids.length > 1) {
      let best = -1, br = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.rank.get(ids[i] + "," + ids[i + 1]);
        if (r !== undefined && r < br) { br = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length;) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(256 + br); i += 2; }
        else { out.push(ids[i]); i += 1; }
      }
      ids = out;
    }
    this.cache.set(key, ids);
    return ids;
  }

  encode(text) {
    const out = [];
    for (const m of text.matchAll(this.pat)) out.push(...this.encodeWord(this.enc.encode(m[0])));
    return out;
  }

  bytes(id) { return this.vocab[id]; }
}

if (typeof module !== "undefined") module.exports = { BPETokenizer };
