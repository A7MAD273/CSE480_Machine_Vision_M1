// The page itself: choosing a photo, running the five networks, drawing the results.

const SIZE = 256;                 // every network reads a 256 x 256 image
const SCORE_THRESHOLD = 0.5;      // same as step 10: a detection counts above this score
const MAX_SIDE = 1400;            // very large photos are drawn at this size on screen
const SLOW_MS = 8000;             // ConvNeXt-Tiny normally needs about 0.6 s on a processor
const CLASS_NAMES = ["Pet", "Background", "Border"];
const CLASS_COLORS = [[10, 163, 140], [38, 60, 92], [242, 164, 19]];
const PET_COLORS = [[10, 163, 140], [232, 93, 70], [92, 108, 224], [242, 164, 19]];

const CLASSIFIERS = [             // the best one first: it gives the big answer
  { key: "convnext_tiny", title: "ConvNeXt-Tiny (tuned)", note: "93.8% on TEST" },
  { key: "swin_t", title: "Swin-Tiny", note: "93.1% on TEST" },
  { key: "efficientnet_b0", title: "EfficientNet-B0", note: "92.9% on TEST" },
];
const SEGMENTERS = [
  { key: "deeplabv3", title: "Pixel classes · DeepLabV3", note: "78.1% mean IoU on TEST" },
  { key: "maskrcnn", title: "Each pet · Mask R-CNN", note: "80.5% mask AP on TEST" },
];
const LOAD_ORDER = ["efficientnet_b0", "deeplabv3", "convnext_tiny", "maskrcnn", "swin_t"];

const $ = id => document.getElementById(id);
const networks = Object.fromEntries(LOAD_ORDER.map(key => [key, new Network(key)]));
const percent = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;

let current = null;               // the photo on screen and everything the networks said about it
let view = "semantic";

// ---------------------------------------------------------------- reading a photo

async function pixelsOf(blob, maxSide = Infinity) {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "#fff";                          // transparent PNGs get a white background
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return { canvas, context, width: canvas.width, height: canvas.height };
}

function dataUrlToBlob(url) {
  const [head, body] = url.split(",");
  const text = atob(body);
  return new Blob([Uint8Array.from(text, c => c.charCodeAt(0))], { type: head.match(/data:(.*?);/)[1] });
}

async function openPhoto(blob, item = null) {
  let photo;
  try {
    photo = await pixelsOf(blob, 4000);
  } catch {
    showMessage("This file is not a photo the browser can open. Try a JPG or PNG.");
    return;
  }
  const rgba = photo.context.getImageData(0, 0, photo.width, photo.height).data;
  const image = resizeLikePillow(rgba, photo.width, photo.height, SIZE);
  let truth = null;
  if (item) {
    const mask = await pixelsOf(dataUrlToBlob(item.mask));
    const values = mask.context.getImageData(0, 0, SIZE, SIZE).data;
    truth = Uint8Array.from({ length: SIZE * SIZE }, (_, i) => values[i * 4]);
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(photo.width, photo.height));
  current = { photo: photo.canvas, width: Math.round(photo.width * scale), height: Math.round(photo.height * scale),
              item, truth, results: {}, errors: {} };
  if (view === "truth" && !truth) view = "semantic";

  $("empty").hidden = true;
  $("picture").hidden = $("tools").hidden = false;
  for (const b of document.querySelectorAll(".thumb")) b.setAttribute("aria-pressed", b.dataset.name === item?.name);
  render();
  runAll(current, image);
}

// ---------------------------------------------------------------- running the networks

// The files are loaded one network after another (smallest first), but every network that is
// ready starts right away. If the person picks another photo meanwhile, old answers are dropped.
async function runAll(target, image) {
  for (const key of LOAD_ORDER) {
    if (target !== current) return;
    try {
      await networks[key].load();
    } catch (error) {
      target.errors[key] = error.message;
      render();
      continue;
    }
    if (target !== current) return;
    networks[key].run(image)
      .then(result => { target.results[key] = result; })
      .catch(error => { target.errors[key] = error.message; })
      .finally(() => { if (target === current) render(); });
  }
}

// ---------------------------------------------------------------- numbers shown on the right

function topThree(probabilities) {
  return Array.from(probabilities, (p, label) => ({ p, label })).sort((a, b) => b.p - a.p).slice(0, 3);
}

// Intersection over union of two masks given as yes/no functions of the pixel number.
function iou(a, b) {
  let both = 0, any = 0;
  for (let i = 0; i < SIZE * SIZE; i++) {
    const x = a(i), y = b(i);
    if (x && y) both++;
    if (x || y) any++;
  }
  return any ? both / any : null;
}

function petsFound({ boxes, scores, masks }) {
  return Array.from(scores, (score, n) => ({
    score, box: boxes.slice(n * 4, n * 4 + 4), mask: masks.subarray(n * SIZE * SIZE, (n + 1) * SIZE * SIZE),
  })).filter(pet => pet.score > SCORE_THRESHOLD);
}

function showMessage(text) {
  $("verdict").innerHTML = "<p></p>";
  $("verdict").firstChild.textContent = text;
}

function waiting(key) {
  if (!current) return `<p class="wait">Waiting for a photo</p>`;
  if (current.errors[key]) return `<p class="wait">Could not run: ${current.errors[key].replace(/</g, "&lt;")}</p>`;
  return `<p class="wait busy">${networks[key].device ? "Working" : "Loading the network"}</p>`;
}

function card({ key, title, note }, body) {
  const ms = current?.results[key]?.ms;
  return `<div class="net"><div class="net-head"><b>${title}</b><span>${ms ? `${(ms / 1000).toFixed(1)} s · ` : ""}${note}</span></div>${body ?? waiting(key)}</div>`;
}

function renderVerdict() {
  if (!current) return showMessage("The breed will appear here.");
  const best = CLASSIFIERS.find(c => current.results[c.key]);
  if (!best) return showMessage("Looking at the photo. The first run takes longer because the networks are loading.");
  const [top] = topThree(current.results[best.key].outputs.probabilities);
  const breed = PET_BREEDS[top.label];
  const lines = [`<p>${breed.species === "cat" ? "Cat" : "Dog"}, <b>${percent(top.p)}</b> confidence from ${best.title}</p>`];
  if (current.item) {
    const right = top.label === current.item.label;
    lines.push(`<p>True breed: <b>${PET_BREEDS[current.item.label].name}</b> <span class="${right ? "ok" : "no"}">${right ? "✓ correct" : "✗ wrong"}</span></p>`);
  } else {
    const found = current.results.maskrcnn && petsFound(current.results.maskrcnn.outputs).length;
    if (found === 0) lines.push(`<p class="no">Mask R-CNN found no pet here, so do not trust the breed.</p>`);
    else if (top.p < 0.5) lines.push(`<p>Low confidence. The networks only know 37 breeds.</p>`);
  }
  $("verdict").innerHTML = `<div class="breed">${breed.name}</div>${lines.join("")}`;
}

function renderClassifiers() {
  $("classifiers").innerHTML = CLASSIFIERS.map(c => {
    const result = current?.results[c.key];
    return card(c, result && topThree(result.outputs.probabilities).map(({ p, label }, i) =>
      `<div class="guess ${i ? "" : "first"}"><span>${PET_BREEDS[label].name}</span><span class="bar"><i style="width:${100 * p}%"></i></span><span>${percent(p, 1)}</span></div>`).join(""));
  }).join("");
}

function renderSegmenters() {
  const semantic = current?.results.deeplabv3?.outputs.classes;
  const instance = current?.results.maskrcnn?.outputs;
  const truth = current?.truth;
  let semanticBody, instanceBody;
  if (semantic) {
    const counts = [0, 0, 0];
    for (const c of semantic) counts[c]++;
    const order = [0, 2, 1], share = c => counts[c] / semantic.length;
    semanticBody = `<div class="share">${order.map(c => `<i style="width:${100 * share(c)}%;background:rgb(${CLASS_COLORS[c]})"></i>`).join("")}</div>
      <p class="small">${order.map(c => `${CLASS_NAMES[c]} <b>${percent(share(c))}</b>`).join(" · ")}</p>`;
    if (truth) {
      const values = [0, 1, 2].map(c => iou(i => semantic[i] === c, i => truth[i] === c)).filter(v => v !== null);
      semanticBody += `<p class="small">Match with the true mask: <b>${percent(values.reduce((a, b) => a + b, 0) / values.length)}</b> mean IoU</p>`;
    }
  }
  if (instance) {
    const pets = petsFound(instance);
    instanceBody = `<p class="small">${pets.length ? `<b>${pets.length} pet${pets.length > 1 ? "s" : ""} found</b>, score ${pets.map(p => percent(p.score)).join(", ")}` : "<b>No pet found</b>"}</p>`;
    if (truth) {
      const match = iou(i => pets.some(p => p.mask[i] > 0.5), i => truth[i] !== 1);
      if (match !== null) instanceBody += `<p class="small">Match with the true mask: <b>${percent(match)}</b> IoU (pet + border)</p>`;
    }
  }
  $("segmenters").innerHTML = card(SEGMENTERS[0], semanticBody) + card(SEGMENTERS[1], instanceBody);
}

// Says where the networks run, and what to do when the browser is much slower than it should be.
function renderDevice() {
  const devices = new Set(LOAD_ORDER.map(key => networks[key].device).filter(Boolean));
  if (!devices.size) return;
  const slow = current?.results.convnext_tiny?.ms > SLOW_MS;
  $("device").textContent = devices.has("gpu") ? "Running on your graphics card." : "Running on your processor.";
  $("slow").hidden = !slow;
}

// ---------------------------------------------------------------- drawing on the photo

// Paints a 256 x 256 overlay (colorOf(pixel) -> [r, g, b] or null) stretched over the photo.
function paint(context, colorOf, opacity) {
  const small = document.createElement("canvas");
  small.width = small.height = SIZE;
  const data = new ImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const color = colorOf(i);
    if (color) data.data.set([...color, 255], i * 4);
  }
  small.getContext("2d").putImageData(data, 0, 0);
  context.globalAlpha = opacity;
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, 0, context.canvas.width, context.canvas.height);
  context.globalAlpha = 1;
}

function drawPets(context, pets, opacity) {
  const sx = context.canvas.width / SIZE, sy = context.canvas.height / SIZE;
  const unit = Math.max(context.canvas.width, context.canvas.height) / 500;
  pets.forEach((pet, n) => paint(context, i => pet.mask[i] > 0.5 ? PET_COLORS[n % PET_COLORS.length] : null, opacity));
  pets.forEach((pet, n) => {
    const color = `rgb(${PET_COLORS[n % PET_COLORS.length]})`;
    const [x1, y1, x2, y2] = [pet.box[0] * sx, pet.box[1] * sy, pet.box[2] * sx, pet.box[3] * sy];
    context.strokeStyle = context.fillStyle = color;
    context.lineWidth = 2.5 * unit;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.font = `650 ${14 * unit}px Bricolage, sans-serif`;
    const label = `Pet ${percent(pet.score)}`, width = context.measureText(label).width + 12 * unit;
    context.fillRect(x1, y1, width, 21 * unit);
    context.fillStyle = "#08201c";
    context.fillText(label, x1 + 6 * unit, y1 + 15.5 * unit);
  });
}

function renderPhoto() {
  if (!current) return;
  const canvas = $("canvas"), context = canvas.getContext("2d"), opacity = $("opacity").value / 100;
  canvas.width = current.width;
  canvas.height = current.height;
  context.drawImage(current.photo, 0, 0, canvas.width, canvas.height);

  const semantic = current.results.deeplabv3?.outputs.classes, instance = current.results.maskrcnn?.outputs;
  const classes = view === "semantic" ? semantic : view === "truth" ? current.truth : null;
  if (classes) paint(context, i => CLASS_COLORS[classes[i]], opacity);
  if (view === "instance" && instance) drawPets(context, petsFound(instance), opacity);

  $("legend").hidden = !classes;
  $("legend").innerHTML = CLASS_NAMES.map((n, c) => `<span><i style="background:rgb(${CLASS_COLORS[c]})"></i>${n}</span>`).join("");
  for (const b of $("views").children) {
    b.setAttribute("aria-pressed", b.dataset.view === view);
    if (b.dataset.view === "truth") b.hidden = !current.truth;
  }
}

function render() {
  renderVerdict();
  renderClassifiers();
  renderSegmenters();
  renderDevice();
  renderPhoto();
}

// ---------------------------------------------------------------- gallery and buttons

const openItem = item => openPhoto(dataUrlToBlob(item.image), item);

function buildGallery() {
  for (const item of PET_GALLERY) {
    const button = document.createElement("button");
    button.className = "thumb";
    button.dataset.name = item.name;
    button.dataset.species = item.species;
    button.setAttribute("aria-pressed", "false");
    button.innerHTML = `<img alt="">${PET_BREEDS[item.label].name}`;
    button.firstChild.src = item.image;
    button.onclick = () => openItem(item);
    $("strip").append(button);
  }
}

$("filter").onclick = ({ target }) => {
  if (!target.dataset.filter) return;
  for (const b of $("filter").children) b.setAttribute("aria-pressed", b === target);
  for (const t of $("strip").children) t.hidden = target.dataset.filter !== "all" && t.dataset.species !== target.dataset.filter;
  $("strip").scrollLeft = 0;
};
$("random").onclick = () => {
  const shown = [...$("strip").children].filter(t => !t.hidden && t.getAttribute("aria-pressed") !== "true");
  const pick = shown[Math.floor(Math.random() * shown.length)];
  pick.scrollIntoView({ block: "nearest", inline: "center" });
  pick.click();
};
$("views").onclick = ({ target }) => {
  if (target.dataset.view) { view = target.dataset.view; renderPhoto(); }
};
$("opacity").oninput = renderPhoto;
$("choose").onclick = $("another").onclick = () => $("file").click();
$("file").onchange = () => {
  if ($("file").files[0]) openPhoto($("file").files[0]);
  $("file").value = "";
};

// The whole window accepts a dropped photo, and Ctrl+V pastes one.
let dragDepth = 0;
const hasFile = event => [...event.dataTransfer.types].includes("Files");
addEventListener("dragenter", e => { if (hasFile(e)) { dragDepth++; $("dropping").hidden = false; } });
addEventListener("dragleave", e => { if (hasFile(e) && --dragDepth <= 0) { dragDepth = 0; $("dropping").hidden = true; } });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => {
  e.preventDefault();
  dragDepth = 0;
  $("dropping").hidden = true;
  if (e.dataTransfer.files[0]) openPhoto(e.dataTransfer.files[0]);
});
addEventListener("paste", e => { if (e.clipboardData.files[0]) openPhoto(e.clipboardData.files[0]); });

buildGallery();
render();

// On this computer the files are local, so get the networks ready before the first photo.
if (location.protocol === "file:") (async () => {
  for (const key of LOAD_ORDER) await networks[key].load().catch(() => {});
})();
