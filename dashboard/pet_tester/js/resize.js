// Resize an image to 256 x 256 exactly like Pillow's Image.resize(..., BILINEAR) in step 01.
// The browser's own resize gives slightly different pixels, which would change the predictions.

const PRECISION = 22;      // Pillow stores the filter weights as integers with 22 fractional bits

// For every output pixel: the first input pixel it reads and the weights of all pixels it reads.
function filterWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const support = Math.max(scale, 1);
  const list = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(center - support + 0.5));
    const last = Math.min(inSize, Math.floor(center + support + 0.5));
    const w = [];
    let sum = 0;
    for (let x = first; x < last; x++) {
      const value = Math.max(0, 1 - Math.abs((x + 0.5 - center) / support));
      w.push(value);
      sum += value;
    }
    list.push({ first, w: w.map(v => Math.floor(0.5 + (v / sum) * 2 ** PRECISION)) });
  }
  return list;
}

const toByte = v => Math.min(255, Math.max(0, Math.floor((v + 2 ** (PRECISION - 1)) / 2 ** PRECISION)));

// rgba: pixels of a canvas (width * height * 4). Returns size * size * 3 bytes.
function resizeLikePillow(rgba, width, height, size) {
  const columns = filterWeights(width, size), rows = filterWeights(height, size);
  const middle = new Uint8Array(height * size * 3);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < size; x++) {
      const { first, w } = columns[x];
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < w.length; k++) sum += rgba[(y * width + first + k) * 4 + c] * w[k];
        middle[(y * size + x) * 3 + c] = toByte(sum);
      }
    }
  const out = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const { first, w } = rows[y];
    for (let i = 0; i < size * 3; i++) {
      let sum = 0;
      for (let k = 0; k < w.length; k++) sum += middle[(first + k) * size * 3 + i] * w[k];
      out[y * size * 3 + i] = toByte(sum);
    }
  }
  return out;
}
