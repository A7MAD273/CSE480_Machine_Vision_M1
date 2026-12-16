/* Dashboard renderer: reads window.DATA (written by src/build_outputs.py from the real result files). */
(function () {
const D = window.DATA;
const $ = (s) => document.querySelector(s);
const pct = (v, d = 1) => v == null ? "–" : (100 * v).toFixed(d) + "%";
const num = (v, d = 2) => v == null || Number.isNaN(v) ? "–" : (typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString("en") : v.toFixed(d)) : v);
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const LBL = { color: "Colour", lbp: "LBP", glcm: "GLCM", hog: "HOG", pooled_hog: "Pooled HOG", handcrafted: "All handcrafted", transformer: "Swin-T backbone", bovw: "BoVW", all: "ALL" };
const T12 = Object.fromEntries(D.t12.map((r) => [r.feature_set, r]));
const best = D.t12.reduce((a, b) => (b.knn_test_acc > a.knn_test_acc ? b : a));
const sel = D.prep_cfg.SELECTED;

/* ---------- theme */
try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) {}
$("#themeBtn").onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const nxt = cur === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = nxt; try { localStorage.setItem("theme", nxt); } catch (e) {}
};

/* ---------- generic sortable table */
function table(el, rows, cols, opts = {}) {
  const box = typeof el === "string" ? $(el) : el;
  let sortK = null, asc = true;
  function draw() {
    let r = rows.slice();
    if (sortK) r.sort((a, b) => { const x = a[sortK], y = b[sortK]; return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1); });
    let h = "<table><thead><tr>" + cols.map((c) => `<th data-k="${c.k}">${c.t}${sortK === c.k ? (asc ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr></thead><tbody>";
    for (const row of r) {
      h += `<tr class="${opts.hl && opts.hl(row) ? "hl" : ""}">` + cols.map((c) => {
        const v = c.f ? c.f(row[c.k], row) : row[c.k];
        return `<td class="${typeof row[c.k] === "number" || c.num ? "num" : ""}">${v == null ? "–" : v}</td>`;
      }).join("") + "</tr>";
    }
    box.innerHTML = h + "</tbody></table>";
    box.querySelectorAll("th").forEach((th) => th.onclick = () => { const k = th.dataset.k; asc = sortK === k ? !asc : true; sortK = k; draw(); });
  }
  draw();
}

/* ---------- small values in the prose */
const S0 = D.stage0;
const V = {
  valratio: D.dataset_cfg.VAL_RATIO, seed: D.dataset_cfg.RANDOM_SEED,
  ntrain: S0.counts.train.toLocaleString("en"), nval: S0.counts.val.toLocaleString("en"), ntest: S0.counts.test.toLocaleString("en"),
  valshare: pct(S0.val_share_per_breed.min) + " و " + pct(S0.val_share_per_breed.max),
  prepsel: sel.description, ncols: D.dict.length.toLocaleString("en"),
  dictok: D.validation.dictionary_errors.length === 0 ? "✓ مفيش أخطاء" : "✗ " + D.validation.dictionary_errors.join("; "),
  kpmean: D.bovw_meta.mean_keypoints_per_image.toFixed(0), kpmin: D.bovw_meta.min_keypoints, kpmax: D.bovw_meta.max_keypoints,
  vsample: D.bovw_meta.vocab_sample_shape[0].toLocaleString("en"),
};
document.querySelectorAll("[data-v]").forEach((e) => (e.textContent = V[e.dataset.v]));

/* ---------- 1 overview */
$("#kpis").innerHTML = [
  ["7,349", "صورة · 37 breed"], [`${S0.counts.train} / ${S0.counts.val} / ${S0.counts.test}`, "TRAIN / VAL / TEST"],
  [pct(best.knn_test_acc), `أحسن TEST accuracy (${LBL[best.feature_set]}, K=${best.knn_K} ${best.knn_distance})`],
  [pct(T12.handcrafted.knn_test_acc), "All handcrafted (TEST, tuned K-NN)"],
  [pct(T12.all.knn_test_acc), "ALL (TEST)"], [D.dict.length.toLocaleString("en"), "عمود في X_ALL"],
].map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
$("#miniflow").innerHTML = ["Images", "Splits", "Preprocessing", "Colour | LBP | GLCM | HOG | PHOG", "Swin-T", "SIFT → BoVW", "ALL", "mRMR 20/50/100", "Standardise", "1-NN / K-NN", "Predictions"]
  .map((t) => `<div class="node"><b>${t}</b></div>`).join('<span class="arrow">→</span>');

/* ---------- 2 dataset */
$("#dsval").innerHTML = `<ul>
<li>عدد الصور = ${S0.validation.n_images.toLocaleString("en")}، وعدد الـ breeds = ${S0.validation.n_breeds}، والـ ids والأسماء unique: ${S0.validation.unique_ids && S0.validation.unique_names ? "✓" : "✗"}، وكل label ليه breed واحد: ${S0.validation.label_breed_consistent ? "✓" : "✗"}.</li>
<li>صور مش بتتفتح: ${S0.unreadable.length}. أنواع الصور: ${Object.entries(S0.validation.modes).map(([k, v]) => k + " = " + v).join("، ")} (الـ RGBA بتتحول RGB).</li>
<li>الأحجام الأصلية مختلفة: العرض من ${S0.validation.width.min} لـ ${S0.validation.width.max} (المتوسط ${S0.validation.width.mean.toFixed(0)})، والطول من ${S0.validation.height.min} لـ ${S0.validation.height.max}. علشان كده لازم resizing.</li></ul>`;
table("#tbl-dist", D.distribution, [{ k: "label", t: "label" }, { k: "breed", t: "breed" }, { k: "species", t: "species" }, { k: "train", t: "TRAIN" }, { k: "val", t: "VAL" }, { k: "test", t: "TEST" }, { k: "total", t: "total" }]);

/* ---------- 3 preprocessing */
const T11 = Object.fromEntries(D.t11.map((r) => [r.experiment, r]));
const base = T11.B0;
const P = D.prep_cfg;
const OPS = [
  { code: "mean", exp: "F1", t: "Mean filter", math: "out(y,x) = (1/k²) Σ<sub>i,j</sub> I(y+i, x+j)", par: `MEAN_KERNEL_SIZE = ${P.MEAN_KERNEL_SIZE}`,
    why: "3×3 هو أصغر kernel بيشيل noise البكسل. عند 128×128 الـ 5×5 بيمسح texture الفرو اللي LBP وGLCM محتاجينه.",
    eff: "بيعمل smooth لكل حاجة بالتساوي، الحواف والـ texture كمان. علشان كده الـ histogram بيضيق شوية (القيم المتطرفة بتقل)." },
  { code: "gaussian", exp: "F2", t: "Gaussian filter", math: "G(x,y) = exp(−(x²+y²)/(2σ²)) / Σ G", par: `GAUSSIAN_KERNEL_SIZE = ${P.GAUSSIAN_KERNEL_SIZE}, σ = ${P.GAUSSIAN_SIGMA}`,
    why: "الـ kernel لازم يغطي ±2σ (2×2+1 = 5) عشان الـ Gaussian ميتقطعش. σ=1 بيدّي blur خفيف قريب من الـ mean 3×3، فالمقارنة بينهم عادلة.",
    eff: "smoothing أنعم من الـ mean (البكسلات القريبة وزنها أكبر)، لكن برضه بيمسح التفاصيل الصغيرة." },
  { code: "median", exp: "F3", t: "Median filter", math: "out(y,x) = median{ I(y+i, x+j) : |i|,|j| ≤ r }", par: `MEDIAN_KERNEL_SIZE = ${P.MEDIAN_KERNEL_SIZE}`,
    why: "3×3 بيشيل الـ salt-and-pepper وبقع الـ JPEG وبيحافظ على الحواف. النوافذ الأكبر بتشيل الحاجات الرفيعة زي الشنب والفرو.",
    eff: "non-linear: بكسل شاذ واحد مبيحرّكش الـ median، فالحواف بتفضل حادة أكتر من الـ mean والـ Gaussian." },
  { code: "hist_eq", exp: "C1", t: "Histogram equalisation", math: "T(v) = round( (cdf(v) − cdf<sub>min</sub>) / (N − cdf<sub>min</sub>) · 255 )", par: "مفيش parameters. بيتطبق على V channel (HSV)",
    why: "بيشتغل على V بس عشان الـ hue (لون الفرو) ميتغيرش. لو اتطبق على R وG وB كل واحد لوحده هيطلّع ألوان غلط.",
    eff: "بيوزّع القيم على 0..255 كلها، والـ histogram بيبقى تقريباً flat. بيعلّي الـ contrast جامد، لكن بيكبّر noise الخلفية كمان، وبيغيّر إحصائيات اللون." },
  { code: "stretch", exp: "C2", t: "Contrast stretching", math: "T(v) = clip( (v − a)/(b − a) · 255 ),  a = P<sub>2</sub>, b = P<sub>98</sub>", par: `percentiles = ${P.STRETCH_LOW_PERCENTILE} / ${P.STRETCH_HIGH_PERCENTILE}`,
    why: "بنتجاهل أغمق وأفتح 2% (highlights وبكسلات شاذة). لو استخدمنا 0/100، الـ stretching مش هيعمل حاجة في أغلب الصور لأنها أصلاً فيها 0 و255.",
    eff: "linear: بيمطّ الـ histogram من غير ما يغيّر شكله. أهدى من الـ equalisation." },
  { code: "per_image", exp: "N1", t: "Per-image intensity normalisation", math: "z = (x − μ<sub>img</sub>)/σ<sub>img</sub>,   x' = " + P.NORM_TARGET_MEAN + " + " + P.NORM_TARGET_STD + "·z", par: `target mean ${P.NORM_TARGET_MEAN}, target std ${P.NORM_TARGET_STD} (لكل channel)`,
    why: "بعد الـ z-score بنرجّع الصورة 8-bit بـ mean 128 وstd 48 (±2.66σ بتدخل جوه 0..255)، عشان الـ histograms والـ GLCM يفضلوا شغالين.",
    eff: "كل الصور بيبقى ليها نفس المتوسط والـ spread لكل channel، فبيشيل فرق الإضاءة العام. بس كمان بيشيل معلومة اللون المتوسط، ودي مفيدة للـ breed." },
  { code: "resize", exp: "R1/R2", t: "Resizing 128 / 96 / 64", math: "cv2.resize(INTER_AREA): كل بكسل جديد = متوسط البكسلات اللي بيغطيها", par: "128 (baseline) و 96 و 64",
    why: "الدكتور طالب يقارن الـ 3 أحجام دول بالظبط. الـ resizing بمكتبة مسموح.",
    eff: "الحجم الأصغر بيشيل التفاصيل الدقيقة والـ noise، وبيقلل عدد features الـ HOG، وبيسرّع الـ extraction جداً." },
];
let exIdx = 0;
function prepTab(i) {
  const o = OPS[i];
  document.querySelectorAll("#prepTabs button").forEach((b, j) => b.classList.toggle("on", i === j));
  const rows = o.code === "resize" ? [base, T11.R1, T11.R2] : [base, T11[o.exp]];
  const after = o.code === "resize" ? `ex${exIdx}_r64.png` : `ex${exIdx}_${o.code}.png`;
  const fig = o.code === "resize" ? "prep_resize.png" : `prep_${o.code}.png`;
  const chosen = o.code === "resize" ? sel.resize !== 128 : (sel.filter === o.code || sel.contrast === o.code || sel.normalisation === o.code);
  $("#prepBody").innerHTML = `
  <h3>${o.t}</h3>
  <div class="grid2"><div>
    <div class="compare" id="cmp"><img src="assets/ex${exIdx}_orig.png" alt="original"><img class="top" src="assets/${after}" alt="after"><div class="bar"></div></div>
    <div class="compare-lbl"><span>after: ${o.code === "resize" ? "64×64" : o.t}</span><span>original 128×128</span></div>
    <input type="range" min="0" max="100" value="50" id="cmpR">
    <p style="text-align:center"><select id="exSel">${Object.entries(D.examples).map(([k, b]) => `<option value="${k}" ${+k === exIdx ? "selected" : ""}>${b}</option>`).join("")}</select></p>
  </div><div>
    <div class="math">${o.math}</div>
    <table class="mtable"><tbody>
    <tr><td>Parameters</td><td>${o.par}</td></tr>
    <tr><td>ليه القيم دي؟</td><td>${o.why}</td></tr>
    <tr><td>إيه اللي بيتغير في الصورة</td><td>${o.eff}</td></tr>
    <tr><td>Fixed</td><td>كل الـ handcrafted descriptors بالـ defaults + 1-NN Euclidean + standardisation من TRAIN</td></tr>
    <tr><td>Changed</td><td>${o.code === "resize" ? "الـ resolution بس" : o.t + " بس، والباقي زي الـ baseline"}</td></tr>
    <tr><td>Output matrix</td><td class="en">${rows.slice(1).map((r) => `X_train 2944×${r.feature_count}, X_val 736×${r.feature_count}`).join(" | ")}</td></tr>
    </tbody></table>
  </div></div>
  <div class="tbl-wrap"><table><thead><tr><th>experiment</th><th>configuration</th><th>VAL 1-NN acc</th><th>Δ vs baseline</th><th>features</th><th>ms / image</th></tr></thead><tbody>
  ${rows.map((r) => `<tr class="${r.experiment === "B0" ? "" : "hl"}"><td>${r.experiment}</td><td class="en">${r.configuration}</td><td class="num">${pct(r.val_accuracy_1nn, 2)}</td><td class="num">${r.experiment === "B0" ? "–" : ((r.val_accuracy_1nn - base.val_accuracy_1nn) * 100 >= 0 ? "+" : "") + ((r.val_accuracy_1nn - base.val_accuracy_1nn) * 100).toFixed(2) + " pts"}</td><td class="num">${r.feature_count}</td><td class="num">${r.time_per_image_ms.toFixed(1)}</td></tr>`).join("")}
  </tbody></table></div>
  <p><b>القرار:</b> ${chosen ? "✓ <b>اتاخد</b> في الـ configuration النهائية، لأنه أعلى من الـ baseline في VAL." : "✗ <b>متاخدش</b>، لأنه مبيعدّيش الـ baseline في VAL."}</p>
  <img class="fig" src="assets/${fig}" alt="${o.t}" style="max-width:min(100%,640px)">
  <p class="cap">Figure 1: الصورة والـ histogram (V channel) قبل وبعد.</p>`;
  const r = $("#cmpR"), top = $("#cmp .top"), bar = $("#cmp .bar");
  r.oninput = () => { top.style.clipPath = `inset(0 ${100 - r.value}% 0 0)`; bar.style.left = r.value + "%"; };
  $("#exSel").onchange = (e) => { exIdx = +e.target.value; prepTab(i); };
}
$("#prepTabs").innerHTML = OPS.map((o, i) => `<button>${o.t}</button>`).join("");
document.querySelectorAll("#prepTabs button").forEach((b, i) => (b.onclick = () => prepTab(i)));
prepTab(0);
table("#tbl-11", D.t11, [{ k: "experiment", t: "Exp" }, { k: "group", t: "group" }, { k: "configuration", t: "configuration" },
  { k: "val_accuracy_1nn", t: "VAL 1-NN acc", f: (v) => pct(v, 2) }, { k: "feature_count", t: "features" }, { k: "time_per_image_ms", t: "ms / image", f: (v) => v.toFixed(1) },
  { k: "val_acc_color", t: "colour only", f: (v) => pct(v) }, { k: "val_acc_lbp", t: "LBP only", f: (v) => pct(v) }, { k: "val_acc_hog", t: "HOG only", f: (v) => pct(v) }],
  { hl: (r) => r.configuration === sel.description });
$("#prepDecision").innerHTML = `<b>الـ configuration النهائية: <span class="en">${sel.description}</span></b> (VAL 1-NN = ${pct(sel.val_accuracy_1nn, 2)}). الخطوات بالترتيب:<ul>${sel.decision_log.map((s) => `<li class="en" style="text-align:left">${esc(s)}</li>`).join("")}</ul>
<b>تفسير:</b> كل الـ filters والـ contrast والـ normalisation <b>قللت</b> الـ accuracy. الـ filters بتمسح الـ texture اللي LBP وGLCM معتمدين عليه (LBP لوحده نزل من ${pct(base.val_acc_lbp)} لـ ${pct(T11.F2.val_acc_lbp)} مع الـ Gaussian). والـ equalisation والـ normalisation بيغيّروا إحصائيات اللون، والـ colour features بتقع (من ${pct(base.val_acc_color)} لـ ${pct(T11.N1.val_acc_color)}). الحاجة الوحيدة اللي حسّنت هي 64×64، و<b>بفرق صغير جداً</b> (${((T11.R2.val_accuracy_1nn - base.val_accuracy_1nn) * 736).toFixed(0)} صورة زيادة صح من 736). الفرق ده جوه الـ noise بتاع VAL (الـ standard error حوالي ±1.3 نقطة)، فاللي نقدر نقوله بأمانة إن 64×64 <b>مش أوحش</b> من 128×128. بس هو أسرع ${(base.time_per_image_ms / T11.R2.time_per_image_ms).toFixed(1)} مرات وفيه features أقل بنسبة ${(100 * (1 - T11.R2.feature_count / base.feature_count)).toFixed(0)}%، وده سبب إضافي معقول. القاعدة المكتوبة قبل التجربة طبّقناها زي ما هي.`;

/* ---------- 4 handcrafted families */
const FC = D.feature_cfg;
const tune = (fam) => D.tuning.filter((r) => r.family === fam);
const FAMS = [
  { k: "color", t: "Colour (Family A)", math: "μ = (1/N)Σx,  σ = √((1/N)Σ(x−μ)²),  skew = E[(x−μ)³]/σ³,  kurt = E[(x−μ)⁴]/σ⁴ − 3",
    what: "إحصائيات لكل channel من R وG وB وH وS وV، وhistogram لكل channel من RGB، وhue histogram. كل histogram بيتعمله normalise لمجموع 1.",
    dims: `6 channels × 4 stats = 24، و3 × ${FC.RGB_HIST_BINS} RGB bins = ${3 * FC.RGB_HIST_BINS}، و${FC.HUE_HIST_BINS} hue bins. المجموع = ${24 + 3 * FC.RGB_HIST_BINS + FC.HUE_HIST_BINS}`,
    params: `RGB_HIST_BINS = ${FC.RGB_HIST_BINS} (متجرّب: 8/16/32)، HUE_HIST_BINS = ${FC.HUE_HIST_BINS} (متجرّب: 12/18/36، bin = 20°)`,
    alt: "8 bins خشنة زيادة (درجات البني والرملي بتقع في نفس الـ bin)، و32 بتعمل histograms فيها noise كتير مع 4,096 بكسل بس." },
  { k: "lbp", t: "Uniform LBP (Family B1)", math: "LBP = Σ<sub>p=0</sub><sup>P−1</sup> s(g<sub>p</sub> − g<sub>c</sub>) 2<sup>p</sup>,  s(t) = 1 if t ≥ 0;  uniform ⇔ U ≤ 2 transitions",
    what: "كل بكسل بيتقارن بـ P جار على دايرة نصف قطرها R (bilinear interpolation)، والـ bits بتكوّن كود. الأكواد اللي فيها ≤ 2 transitions اسمها uniform، وكل واحد ليه bin لوحده (58 لـ P=8)، والباقي كلهم في bin واحد. الـ uniform patterns هي حواف وزوايا وبقع ومناطق flat، يعني micro-texture.",
    dims: `${FC.LBP_NEIGHBORS === 8 ? 59 : 243} bins × (1 full image + ${FC.LBP_GRID_ROWS}×${FC.LBP_GRID_COLS} cells) = ${(FC.LBP_NEIGHBORS === 8 ? 59 : 243) * (1 + FC.LBP_GRID_ROWS * FC.LBP_GRID_COLS)}`,
    params: `LBP_NEIGHBORS = ${FC.LBP_NEIGHBORS}، LBP_RADIUS = ${FC.LBP_RADIUS} (متجرّب: (8,1) و(8,2) و(16,2))، grid = ${FC.LBP_GRID_ROWS}×${FC.LBP_GRID_COLS} (متجرّب: 2×2 و3×3 و4×4)`,
    alt: "P=16 بيدّي 243 bin لكل منطقة، يعني 4,131 feature، وكل bin بيبقى فيه بكسلات قليلة جداً عند 64×64 فالأداء وقع. والـ grid الأكبر بيعمل cells صغيرة (16×16 بكسل لكل خلية في 4×4) والـ histograms بتبقى noisy." },
  { k: "glcm", t: "GLCM (Family B2)", math: "contrast = Σ(i−j)²P,  homogeneity = ΣP/(1+(i−j)²),  energy = ΣP²,  correlation = Σ(i−μ)(j−μ)P/σ²,  entropy = −ΣP log₂P",
    what: "بنعمل quantize للـ grey لـ L مستوى، وبنعد كل زوج (i عند بكسل، وj عند البكسل اللي على مسافة d في اتجاه θ). بنعمل الـ matrix symmetric ونقسم على المجموع، وبعدين نطلّع 5 statistics.",
    dims: `5 stats × ${FC.GLCM_DISTANCES.length} distances × ${FC.GLCM_ANGLES_DEG.length} angles = ${5 * FC.GLCM_DISTANCES.length * FC.GLCM_ANGLES_DEG.length}`,
    params: `GLCM_GRAY_LEVELS = ${FC.GLCM_GRAY_LEVELS} (متجرّب: 16/32/64)، distances = [${FC.GLCM_DISTANCES}] (متجرّب: [1] و[1,2,4] و[1,2,4,8])، angles = ${FC.GLCM_ANGLES_DEG.join("°, ")}° (engineering default: الـ 4 اتجاهات المعتادة اللي بتغطي كل الاتجاهات لأن الـ GLCM symmetric)`,
    alt: "الـ quantization بيقلل حجم الـ matrix من 256×256 (65,536 خانة بتتملا من 4,096 زوج بس) لـ L×L، فالاحتمالات تبقى مستقرة. المسافات الكبيرة (8) بتلقط texture أخشن (البقع والخطوط في الفرو)." },
  { k: "hog", t: "HOG (Family C1)", math: "Gx = I(x+1)−I(x−1),  Gy = I(y+1)−I(y−1),  m = √(Gx²+Gy²),  θ = atan2(Gy,Gx) mod 180°;  L2-Hys: v/√(‖v‖²+ε²) → clip 0.2 → renorm",
    what: "الـ gradients، وبعدين histogram لاتجاهات الحواف في كل cell (كل بكسل بيصوّت بالـ magnitude بتاعه لأقرب 2 bins)، وبعدين blocks من 2×2 cells بتتحرك cell واحدة كل مرة، وكل block بيتعمله L2-Hys normalise عشان يقاوم تغيّر الإضاءة.",
    dims: `${sel.resize}/${FC.HOG_CELL_SIZE} = ${sel.resize / FC.HOG_CELL_SIZE} cells، و${sel.resize / FC.HOG_CELL_SIZE - FC.HOG_BLOCK_SIZE + 1}×${sel.resize / FC.HOG_CELL_SIZE - FC.HOG_BLOCK_SIZE + 1} blocks × ${FC.HOG_BLOCK_SIZE}×${FC.HOG_BLOCK_SIZE} cells × ${FC.HOG_ORIENTATION_BINS} bins = ${T12.hog.feature_count}`,
    params: `HOG_CELL_SIZE = ${FC.HOG_CELL_SIZE} (متجرّب: 8/16/32)، HOG_ORIENTATION_BINS = ${FC.HOG_ORIENTATION_BINS} (متجرّب: 6/9/12)، HOG_BLOCK_SIZE = ${FC.HOG_BLOCK_SIZE} (engineering default من Dalal & Triggs)`,
    alt: "الـ cell 32 عند 64×64 بيدّي 2×2 cells بس وبيضيّع الشكل. و12 bins بتقسم الأصوات على bins أكتر من غير فايدة. 9 bins (20° للـ bin) هي القيمة الكلاسيكية وطلعت الأحسن." },
  { k: "pooled_hog", t: "Pooled HOG (Family C2)", math: "b̄ = mean of the block's cells;  region(r,c) = mean of b̄ in a G×G grid;  v = concat / ‖concat‖₂",
    what: "من نفس الـ HOG blocks: بناخد متوسط الـ cells جوه كل block، وبعدين mean pooling على grid من G×G مناطق، وبعدين L2. بنحتفظ بـ 'أنهي اتجاهات موجودة في أنهي جزء من الصورة' من غير المكان الدقيق، فبيتحمّل الإزاحات الصغيرة وتغيّر الوضعية.",
    dims: `${FC.HOG_POOLING_GRID}×${FC.HOG_POOLING_GRID} regions × ${FC.HOG_ORIENTATION_BINS} bins = ${FC.HOG_POOLING_GRID ** 2 * FC.HOG_ORIENTATION_BINS} (بدل ${T12.hog.feature_count})`,
    params: `HOG_POOLING_GRID = ${FC.HOG_POOLING_GRID} (متجرّب: 2/3/4)، HOG_POOLING_METHOD = ${FC.HOG_POOLING_METHOD} (engineering default: الـ mean أهدى في الـ noise من الـ max)`,
    alt: "الـ HOG الأصلي لسه موجود كـ feature set منفصل. الاتنين متقارنين تحت." },
];
function famTab(i) {
  const f = FAMS[i];
  document.querySelectorAll("#famTabs button").forEach((b, j) => b.classList.toggle("on", i === j));
  const tr = tune(f.k); const r = T12[f.k];
  let extra = "";
  if (f.k === "pooled_hog") {
    const h = T12.hog, c = D.hc_cost.time_per_image_s;
    extra = `<h4>HOG مقابل Pooled HOG</h4><div class="tbl-wrap"><table><thead><tr><th></th><th>features</th><th>VAL 1-NN</th><th>VAL tuned K-NN</th><th>TEST tuned K-NN</th><th>ms/image</th></tr></thead><tbody>
    <tr><td>HOG</td><td class="num">${h.feature_count}</td><td class="num">${pct(h.nn1_val_acc)}</td><td class="num">${pct(h.knn_val_acc)}</td><td class="num">${pct(h.knn_test_acc)}</td><td class="num">${(1000 * c.hog).toFixed(2)}</td></tr>
    <tr><td>Pooled HOG</td><td class="num">${r.feature_count}</td><td class="num">${pct(r.nn1_val_acc)}</td><td class="num">${pct(r.knn_val_acc)}</td><td class="num">${pct(r.knn_test_acc)}</td><td class="num">${(1000 * c.pooled_hog).toFixed(2)} (شاملة الـ HOG)</td></tr></tbody></table></div>
    <p>الـ Pooled HOG أصغر ${(h.feature_count / r.feature_count).toFixed(0)} مرة، وبيخسر شوية accuracy (${pct(h.knn_test_acc - r.knn_test_acc)} على TEST). يعني المكان الدقيق للحواف كان بيدّي معلومة مفيدة.</p>`;
  }
  $("#famBody").innerHTML = `<h3>${f.t}</h3>
  <div class="math">${f.math}</div>
  <table class="mtable"><tbody>
  <tr><td>بيعمل إيه</td><td>${f.what}</td></tr>
  <tr><td>Parameters المختارة</td><td>${f.params}</td></tr>
  <tr><td>ليه مش البدائل</td><td>${f.alt}</td></tr>
  <tr><td>عدد الـ features (محسوب)</td><td class="en">${f.dims}</td></tr>
  <tr><td>Matrix</td><td class="en">X_${f.k.toUpperCase()}: TRAIN ${S0.counts.train}×${r.feature_count}, VAL ${S0.counts.val}×${r.feature_count}, TEST ${S0.counts.test}×${r.feature_count}</td></tr>
  <tr><td>Extraction time</td><td class="en">${(1000 * D.hc_cost.time_per_image_s[f.k]).toFixed(2)} ms / image (+ ${(1000 * D.hc_cost.preprocessing_per_image_s).toFixed(3)} ms preprocessing)</td></tr>
  <tr><td>النتيجة لوحده</td><td>1-NN VAL ${pct(r.nn1_val_acc)}، وtuned K-NN (K=${r.knn_K}, ${r.knn_distance}): VAL ${pct(r.knn_val_acc)} وTEST ${pct(r.knn_test_acc)}</td></tr>
  </tbody></table>
  ${tr.length ? `<h4>الـ parameters اللي اتجربت (VAL 1-NN، الـ family لوحدها)</h4><div class="tbl-wrap" id="famTune"></div>` : ""}${extra}`;
  if (tr.length) table("#famTune", tr, [{ k: "parameter", t: "parameter" }, { k: "value", t: "value" }, { k: "val_accuracy_1nn", t: "VAL 1-NN", f: (v) => pct(v, 2) }, { k: "feature_count", t: "features" }, { k: "ms_per_image", t: "ms/img", f: (v) => v.toFixed(2) }, { k: "selected", t: "selected", f: (v) => (v ? "✓" : "") }], { hl: (r) => r.selected });
}
$("#famTabs").innerHTML = FAMS.map((f) => `<button>${f.t}</button>`).join("");
document.querySelectorAll("#famTabs button").forEach((b, i) => (b.onclick = () => famTab(i)));
famTab(0);

/* ---------- 5 transformer */
const TM = D.tr_meta, TC = D.transformer_cfg;
$("#trTable").innerHTML = [
  ["TRANSFORMER_BACKBONE", `<span class="en">${TC.TRANSFORMER_BACKBONE}</span> (timm ${"library"})`],
  ["PRETRAINED_WEIGHTS", `<span class="en">${TC.PRETRAINED_WEIGHTS}</span><br><span class="en" style="font-size:12px">${TC.WEIGHTS_URL}</span>`],
  ["FEATURE_LAYER", `<span class="en">${TC.FEATURE_LAYER}</span>`],
  ["Parameters", `${TM.n_parameters.toLocaleString("en")} (trainable: ${TM.trainable_parameters}) · weights file ${TM.weights_file_mb.toFixed(0)} MB`],
  ["Shapes", TM.shapes.map((s) => `<span class="en">${s[0]}: ${s[1].join("×")}</span>`).join("<br>")],
  ["Output matrix", `<span class="en">X_TRANSFORMER: TRAIN ${S0.counts.train}×768, VAL ${S0.counts.val}×768, TEST ${S0.counts.test}×768</span>`],
].map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
$("#trKpis").innerHTML = [[(1000 * TM.time_per_image_s).toFixed(1) + " ms", "وقت الصورة (CPU، batch 32)"], [TM.process_rss_mb_after.toFixed(0) + " MB", "RAM الـ process"], ["768", "embedding dim"], [pct(T12.transformer.knn_test_acc), "TEST accuracy (K-NN)"]]
  .map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

/* ---------- 6 BoVW */
const BM = D.bovw_meta, Vsel = D.bovw_cfg.VOCABULARY_SIZE;
$("#bovwMats").innerHTML = [
  ["SIFT descriptor matrix", `${BM.descriptor_matrix_shape[0].toLocaleString("en")} × 128`, "keypoint", "128 قيمة الـ descriptor"],
  ["Vocabulary sample (TRAIN)", `${BM.vocab_sample_shape[0].toLocaleString("en")} × 128`, "descriptor من TRAIN", "128"],
  ["Visual vocabulary", `${Vsel} × 128`, "visual word (centroid)", "128"],
  ["X_BOVW", `N × ${Vsel}`, "صورة", "نسبة كل word"],
].map((r) => `<tr>${r.map((c, i) => `<td class="${i === 1 ? "num" : ""}">${c}</td>`).join("")}</tr>`).join("");
table("#tbl-bovw", D.bovw_table, [{ k: "vocabulary_size", t: "V" }, { k: "val_accuracy_1nn", t: "VAL 1-NN", f: (v) => pct(v, 2) }, { k: "kmeans_fit_s", t: "k-means s", f: (v) => v.toFixed(1) },
  { k: "encode_ms_per_image", t: "encode ms/img", f: (v) => v.toFixed(2) }, { k: "vocabulary_kb", t: "vocab KB", f: (v) => v.toFixed(0) }, { k: "matrix_mb_all_splits", t: "matrix MB", f: (v) => v.toFixed(2) }, { k: "selected", t: "selected", f: (v) => (v ? "✓" : "") }], { hl: (r) => r.selected });
$("#bovwNote").innerHTML = `<b>القرار: V = ${Vsel}</b>، لأنه أعلى VAL 1-NN accuracy، وكمان الأرخص (k-means أسرع ${(D.bovw_table[2].kmeans_fit_s / D.bovw_table[0].kmeans_fit_s).toFixed(1)} مرة من V=500). <b>تفسير:</b> الـ accuracy بتقل لما الـ V بيكبر لأن كل صورة فيها حوالي ${BM.mean_keypoints_per_image.toFixed(0)} keypoint بس، فمع 500 word الـ histogram بيبقى sparse (أغلب الخانات صفر أو 1-2) والمسافة بين الصور بتبقى noise. الـ BoVW لوحده ضعيف (TEST ${pct(T12.bovw.knn_test_acc)}) لأنه بيرمي مكان النقط خالص، وكتير من الـ keypoints بتيجي من الخلفية.`;

/* ---------- 7 matrix evolution */
const EFF = { new: "matrix جديدة مستقلة", add_cols: "إضافة أعمدة (columns)", remove_cols: "حذف أعمدة", values: "تغيير القيم بس (الأبعاد ثابتة)", new_vector: "vector جديد منفصل" };
const nodes = D.nodes;
$("#flow").innerHTML = nodes.map((n, i) => `<div class="node" data-i="${i}"><b>${n.name}</b><span>${n.shapes && n.shapes.train ? n.shapes.train.join("×") + " (TRAIN)" : (n.rows ? n.rows.toLocaleString("en") + "×" + n.cols : "")}</span></div>`).join('<span class="arrow">→</span>');
function nodeShow(i) {
  const n = nodes[i];
  document.querySelectorAll("#flow .node").forEach((e) => e.classList.toggle("on", +e.dataset.i === i));
  const sh = n.shapes ? Object.entries(n.shapes).map(([s, v]) => `${s.toUpperCase()}: ${v.join(" × ")}`).join(" · ") : (n.rows ? `${n.rows.toLocaleString("en")} × ${n.cols}` : "");
  let viz = "";
  if (n.sample) {
    const c = n.sample[0].length;
    viz = `<div class="matrix-viz" style="grid-template-columns:repeat(${c + 1},auto)">${n.sample.map((r) => r.map((v) => `<div>${v}</div>`).join("") + "<div>…</div>").join("")}${"<div>⋮</div>".repeat(c + 1)}</div><p class="cap">قيم حقيقية: أول 3 صور في VAL × أول ${c} أعمدة.</p>`;
  }
  $("#nodeBody").innerHTML = `<table class="mtable"><tbody>
  <tr><td>Matrix</td><td><b class="en">${n.name}</b></td></tr><tr><td>Shape</td><td class="en">${sh}</td></tr>
  <tr><td>الصف بيمثل</td><td>${n.row_meaning}</td></tr><tr><td>العمود بيمثل</td><td>${n.col_meaning}</td></tr>
  <tr><td>جاية من</td><td class="en">${n.prev}</td></tr><tr><td>العملية</td><td>${n.operation}</td></tr>
  <tr><td>التأثير</td><td><span class="eff ${n.effect}">${EFF[n.effect]}</span></td></tr>
  <tr><td>رايحة لـ</td><td class="en">${n.next}</td></tr>${n.file ? `<tr><td>الملف</td><td><code>${esc(n.file)}</code></td></tr>` : ""}</tbody></table>${viz}`;
}
document.querySelectorAll("#flow .node").forEach((e) => (e.onclick = () => nodeShow(+e.dataset.i)));
nodeShow(nodes.findIndex((n) => n.key === "all"));
const allD = T12.all.feature_count, hcD = T12.handcrafted.feature_count;
const STG = [
  ["Stage 1 – preprocessing", "صور TRAIN/VAL", "N × H × W × 3", "descriptor + 1-NN", "خطوة preprocessing واحدة", "تغيير قيم البكسلات (والـ D مع الـ resizing)", `X_train 2944×D, X_val 736×D (D = ${base.feature_count} عند 128)`, "VAL 1-NN accuracy", `الـ configuration المختارة (${sel.description}) لـ Stage 2`],
  ["Stage 2 – handcrafted", "صور مختارة " + sel.description, "N × " + sel.resize + "×" + sel.resize + "×3", "preprocessing المختار", "parameter واحد لكل family في الـ tuning", "matrices جديدة لكل family، وبعدين إضافة أعمدة", `X_HANDCRAFTED N×${hcD}`, "VAL 1-NN لكل family", "X_COLOR … X_POOLED_HOG و X_HANDCRAFTED"],
  ["Stage 3 – transformer", "صور 224×224", "N × 224×224×3", "الموديل والـ weights (frozen)", "–", "matrix جديدة", "X_TRANSFORMER N×768", "–", "X_TRANSFORMER"],
  ["Stage 4 – BoVW", "SIFT descriptors", `${BM.descriptor_matrix_shape[0].toLocaleString("en")}×128`, "SIFT، و≤200/صورة، وseed", "V ∈ {100,200,500}", "matrix جديدة (صف لكل صورة)", `X_BOVW N×${Vsel}`, "VAL 1-NN", "X_BOVW"],
  ["Stage 5 – integration", "X_HANDCRAFTED, X_TRANSFORMER, X_BOVW", `N×${hcD}, N×768, N×${Vsel}`, "ترتيب الصور (image_id)", "–", "إضافة أعمدة (horizontal concat)", `X_ALL N×${allD}`, "فحص الـ ids والـ labels والـ NaN", "X_ALL"],
  ["Stage 7 – mRMR", "X_ALL (TRAIN)", `2944×${allD}`, "الـ package وrelevance=F وredundancy=corr", "k ∈ {20,50,100}", "حذف أعمدة", "X_MRMR_k N×k", "VAL accuracy (Table 1.4)", "X_MRMR_k"],
  ["Stage 8 – standardisation", "أي X", "N×D", "μ وσ من TRAIN", "–", "تغيير القيم بس", "Z N×D", "–", "Z"],
  ["Stages 9-10 – 1-NN/K-NN", "Z_train, Z_val, Z_test", "N×D", "uniform votes وtie-break", "K، والمسافة", "vector predictions منفصل", "ŷ_val (736)، ŷ_test (3669)", "VAL accuracy، وبعدين TEST مرة واحدة", "metrics وconfusion matrices"],
];
$("#stageMats").innerHTML = `<div class="tbl-wrap"><table><thead><tr><th>Stage</th><th>Input matrix</th><th>Input shape</th><th>Fixed</th><th>Changed</th><th>Rows/Columns</th><th>Output</th><th>Selection</th><th>Next input</th></tr></thead><tbody>${STG.map((r) => `<tr>${r.map((c, j) => `<td style="white-space:normal" class="${j === 2 || j === 6 ? "en" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
<p>نتيجة فحص كل الـ matrices (shape، وids مطابقة للـ split، وfinite، وlabels في المدى): ${Object.entries(D.validation).filter(([k]) => ["train", "val", "test"].includes(k)).every(([, v]) => Object.values(v).every((r) => Object.entries(r).every(([kk, vv]) => kk === "shape" || vv))) ? '<span class="ok">✓ كله سليم</span>' : '<span class="no">✗ فيه مشكلة</span>'} (<code>results/milestone1/metrics/stage5_matrix_validation.json</code>).</p>`;

/* ---------- 8 dictionary */
table("#tbl-schema", Object.entries(D.dict_schema).map(([k, v]) => ({ field: k, meaning: v })), [{ k: "field", t: "field" }, { k: "meaning", t: "meaning" }]);
table("#tbl-ranges", Object.entries(D.dict_matrices).map(([k, v]) => ({ matrix: k, cols: v.n_columns, range: `[${v.all_columns[0]}, ${v.all_columns[1]})`, file: esc(v.file_pattern) })),
  [{ k: "matrix", t: "matrix" }, { k: "cols", t: "columns" }, { k: "range", t: "columns of X_ALL" }, { k: "file", t: "file" }]);
const famSet = [...new Set(D.dict.map((r) => r[3]))];
$("#dictF").innerHTML += famSet.map((f) => `<option>${f}</option>`).join("");
function dictDraw() {
  const q = $("#dictQ").value.toLowerCase(), f = $("#dictF").value;
  const rows = D.dict.filter((r) => (!f || r[3] === f) && (!q || r[1].toLowerCase().includes(q) || r[4].toLowerCase().includes(q)));
  $("#dictCount").textContent = `${rows.length.toLocaleString("en")} عمود${rows.length > 300 ? " (أول 300 معروضين)" : ""}`;
  table("#tbl-dict", rows.slice(0, 300).map((r) => ({ index: r[0], name: r[1], method: r[2], family: r[3], computation: r[4], preprocessing: r[5], resolution: r[6], in_matrix: r[7] })),
    [{ k: "index", t: "index" }, { k: "name", t: "name" }, { k: "method", t: "method" }, { k: "family", t: "family" }, { k: "in_matrix", t: "idx in matrix" }, { k: "computation", t: "computation" }, { k: "preprocessing", t: "preprocessing" }, { k: "resolution", t: "resolution" }]);
}
$("#dictQ").oninput = dictDraw; $("#dictF").onchange = dictDraw; dictDraw();

/* ---------- 9 mRMR */
const MP = D.mrmr.package;
$("#mrmrInfo").innerHTML = [["Package", `<span class="en">${MP.package} ${MP.version} — ${MP.function}</span>`], ["Relevance", MP.relevance], ["Redundancy", MP.redundancy], ["Combination", "<b>Ratio</b> — " + MP.combination], ["Fit on", "TRAIN بس (2,944 صورة)"], ["Applied to", `X_ALL (${allD} عمود)`]]
  .map(([a, b]) => `<tr><td>${a}</td><td class="${a === "Package" ? "" : "en"}" style="text-align:start">${b}</td></tr>`).join("");
table("#tbl-mrmrshape", D.t14.map((r) => ({ k: r.k, before: `TRAIN 2944×${allD}`, after: `TRAIN 2944×${r.k} · VAL 736×${r.k} · TEST 3669×${r.k}`, time: r.selection_time_s, h: r.n_handcrafted, t: r.n_transformer, b: r.n_bovw })),
  [{ k: "k", t: "k" }, { k: "before", t: "before" }, { k: "after", t: "after (columns removed)" }, { k: "time", t: "selection s", f: (v) => v.toFixed(1) }, { k: "h", t: "handcrafted" }, { k: "t", t: "transformer" }, { k: "b", t: "BoVW" }]);
function mrmrTab(k) {
  document.querySelectorAll("#mrmrTabs button").forEach((b) => b.classList.toggle("on", +b.dataset.k === k));
  const r = D.mrmr.runs[k];
  table("#mrmrSel", r.indices.map((idx, i) => ({ rank: i + 1, index: idx, name: r.names[i], family: D.dict[idx][3] })), [{ k: "rank", t: "rank" }, { k: "index", t: "column in ALL" }, { k: "name", t: "name" }, { k: "family", t: "method" }]);
}
$("#mrmrTabs").innerHTML = Object.keys(D.mrmr.runs).map((k) => `<button data-k="${k}">k = ${k}</button>`).join("");
document.querySelectorAll("#mrmrTabs button").forEach((b) => (b.onclick = () => mrmrTab(+b.dataset.k)));
mrmrTab(20);
const kChosen = D.t14.find((r) => r.chosen_on_val);
$("#mrmrNote").innerHTML = `<b>ملاحظة مهمة:</b> في الـ 3 قيم كل الأعمدة المختارة جت من الـ <b>transformer</b>، ومفيش ولا عمود handcrafted أو BoVW. السبب إن الـ F-statistic بتاع أعمدة الـ Swin-T أعلى بكتير. أي عمود handcrafted relevance بتاعه أقل بكتير، وفي نفس الوقت correlated مع أعمدة تانية، فالـ ratio بتاعه مبيوصلش لأول 100. ده متسق مع Table 1.2: الـ transformer لوحده ${pct(T12.transformer.knn_val_acc)} على VAL والـ handcrafted ${pct(T12.handcrafted.knn_val_acc)}.`;

/* ---------- 10 classifiers */
(function () {
  const q = [3, 4], a = [6, 8], b = [1, 0];
  const e = (x, y) => Math.hypot(x[0] - y[0], x[1] - y[1]);
  const c = (x, y) => 1 - (x[0] * y[0] + x[1] * y[1]) / (Math.hypot(...x) * Math.hypot(...y));
  $("#exEuc").innerHTML = `<p class="en">q=(3,4), a=(6,8), b=(1,0): d(q,a)=${e(q, a).toFixed(2)}, d(q,b)=${e(q, b).toFixed(2)} → nearest = b</p>`;
  $("#exCos").innerHTML = `<p class="en">same vectors: d(q,a)=${c(q, a).toFixed(2)} (same direction), d(q,b)=${c(q, b).toFixed(2)} → nearest = a</p>`;
})();
const sets = Object.keys(LBL);
$("#kSet").innerHTML = sets.map((s) => `<option value="${s}">${LBL[s]}</option>`).join("");
function kChart(s) {
  const g = D.t13.filter((r) => r.feature_set === s), Ks = [3, 5, 9, 15];
  const nn1 = T12[s].nn1_val_acc;
  const ys = g.map((r) => r.val_acc).concat([nn1]);
  let lo = Math.min(...ys), hi = Math.max(...ys); const pad = (hi - lo) * 0.15 + 0.002; lo -= pad; hi += pad;
  const W = 640, H = 280, L = 50, R = 20, Tm = 15, B = 35;
  const X = (k) => L + (Ks.indexOf(k) / 3) * (W - L - R), Y = (v) => Tm + (1 - (v - lo) / (hi - lo)) * (H - Tm - B);
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) { const v = lo + (i / 4) * (hi - lo); svg += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity=".12"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${(100 * v).toFixed(1)}%</text>`; }
  Ks.forEach((k) => (svg += `<text x="${X(k)}" y="${H - 12}" text-anchor="middle">K=${k}</text>`));
  svg += `<line x1="${L}" x2="${W - R}" y1="${Y(nn1)}" y2="${Y(nn1)}" stroke="#999" stroke-dasharray="4 3"/><text x="${W - R}" y="${Y(nn1) - 4}" text-anchor="end">1-NN ${(100 * nn1).toFixed(1)}%</text>`;
  [["euclidean", "#257de0"], ["cosine", "#f47230"]].forEach(([d, col]) => {
    const pts = g.filter((r) => r.distance === d);
    svg += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map((r) => X(r.K) + "," + Y(r.val_acc)).join(" ")}"/>`;
    pts.forEach((r) => (svg += `<circle cx="${X(r.K)}" cy="${Y(r.val_acc)}" r="${r.chosen ? 8 : 5}" fill="${col}" stroke="var(--surface)" stroke-width="2" data-t="${LBL[s]} · K=${r.K} · ${d} · VAL ${(100 * r.val_acc).toFixed(2)}%${r.chosen ? " · CHOSEN · TEST " + (100 * r.test_acc_chosen_only).toFixed(2) + "%" : ""}"/>`));
  });
  $("#kChart").innerHTML = svg + "</svg>";
  const tip = $("#tip");
  $("#kChart").querySelectorAll("circle").forEach((c) => { c.onmousemove = (ev) => { tip.style.display = "block"; tip.style.left = ev.clientX + 12 + "px"; tip.style.top = ev.clientY + 12 + "px"; tip.textContent = c.dataset.t; }; c.onmouseleave = () => (tip.style.display = "none"); });
}
$("#kSet").onchange = (e) => kChart(e.target.value); kChart("handcrafted"); $("#kSet").value = "handcrafted";
table("#tbl-13", D.t13.map((r) => ({ ...r, set: LBL[r.feature_set] })), [{ k: "set", t: "feature set" }, { k: "K", t: "K" }, { k: "distance", t: "distance" }, { k: "val_acc", t: "VAL acc", f: (v) => pct(v, 2) }, { k: "val_f1", t: "VAL macro-F1", f: (v) => pct(v, 2) }, { k: "chosen", t: "chosen", f: (v) => (v ? "✓" : "") }, { k: "test_acc_chosen_only", t: "TEST acc (chosen only)", f: (v) => (v == null ? "" : pct(v, 2)) }], { hl: (r) => r.chosen });
const cosWins = sets.filter((s) => T12[s].knn_distance === "cosine").map((s) => LBL[s]);
const eucWins = sets.filter((s) => T12[s].knn_distance === "euclidean").map((s) => LBL[s]);
$("#distNote").innerHTML = `<b>Euclidean ولا Cosine؟</b> الـ <b>cosine</b> كسب في: ${cosWins.join("، ")}. والـ <b>Euclidean</b> كسب في: ${eucWins.join("، ") || "–"}.<br>
التفسير: بعد الـ standardisation، الصورة اللي فيها contrast عالي أو keypoints كتير بيبقى الـ vector بتاعها <i>أطول</i> في كل الاتجاهات. الـ cosine بيتجاهل الطول ده وبيقارن <i>نمط</i> الـ features بس. ده مهم جداً لـ <b>HOG</b> (قوة الحواف بتتغير مع الإضاءة)، ولـ <b>BoVW</b> (histograms sparse، والمهم أنهي words موجودة مش عددها)، ولـ <b>Swin-T</b> (الـ embeddings بتتقارن عادة بالزاوية). وفي <b>ALL</b> الفرق كبير (${pct(D.t13.find((r) => r.feature_set === "all" && r.K === T12.all.knn_K && r.distance === "euclidean").val_acc)} Euclidean مقابل ${pct(T12.all.knn_val_acc)} cosine)، لأن الـ 2,373 عمود handcrafted بتعمل noise في الطول. أما <b>LBP وGLCM</b> فهما features قليلة ومعناها في القيمة نفسها (نسبة pattern أو قيمة contrast)، فالـ Euclidean كان أحسن شوية أو زي الـ cosine.`;

/* ---------- 11 results */
table("#tbl-12", D.t12.map((r) => ({ ...r, set: LBL[r.feature_set], setting: `K=${r.knn_K}, ${r.knn_distance}` })), [
  { k: "set", t: "feature set" }, { k: "feature_count", t: "features" },
  { k: "nn1_val_acc", t: "1-NN VAL acc", f: (v) => pct(v) }, { k: "nn1_val_f1", t: "1-NN VAL F1", f: (v) => pct(v) }, { k: "nn1_test_acc", t: "1-NN TEST acc", f: (v) => pct(v) }, { k: "nn1_test_f1", t: "1-NN TEST F1", f: (v) => pct(v) },
  { k: "setting", t: "chosen K-NN" }, { k: "knn_val_acc", t: "K-NN VAL acc", f: (v) => pct(v) }, { k: "knn_val_f1", t: "K-NN VAL F1", f: (v) => pct(v) }, { k: "knn_test_acc", t: "K-NN TEST acc", f: (v) => pct(v) }, { k: "knn_test_f1", t: "K-NN TEST F1", f: (v) => pct(v) }],
  { hl: (r) => r.feature_set === best.feature_set });
$("#t12Note").innerHTML = `<div class="note"><b>تفسير Table 1.2:</b> الـ <b>Swin-T backbone</b> هو الأحسن بفرق ضخم: TEST ${pct(T12.transformer.knn_test_acc)} بـ 768 feature بس، والـ handcrafted مجتمعين ${pct(T12.handcrafted.knn_test_acc)}. والـ chance مع 37 class حوالي 2.7%. السبب إن تمييز 37 سلالة (fine-grained) محتاج يفهم أجزاء زي شكل الودان والبوز ونقشة الفرو، والموديل اتعلم ده من ملايين الصور. أما اللون والـ texture المحلي والحواف فبيختلفوا مع الخلفية والإضاءة والوضعية أكتر ما بيختلفوا مع السلالة.
<br>والمفاجأة إن <b>ALL أوحش من الـ transformer لوحده</b> (${pct(T12.all.knn_test_acc)} مقابل ${pct(T12.transformer.knn_test_acc)}). الـ K-NN بيدّي كل عمود نفس الوزن بعد الـ standardisation، والـ ${hcD + Vsel} عمود الضعيفين بيغرّقوا الـ 768 عمود الكويسين في المسافة. علشان كده الـ feature selection مهم (Table 1.4).
<br>وكمان الـ K-NN المتظبط بيكسب 1-NN في أغلب الـ sets، والمكسب أوضح في ALL (من ${pct(T12.all.nn1_test_acc)} لـ ${pct(T12.all.knn_test_acc)} على TEST)، لأن تصويت كذا جار بيقلل تأثير جار واحد غلط.</div>`;
table("#tbl-14", D.t14, [{ k: "k", t: "k" }, { k: "knn_setting", t: "K-NN (from Table 1.3, ALL)" }, { k: "val_acc", t: "VAL acc", f: (v) => pct(v, 2) }, { k: "val_f1", t: "VAL F1", f: (v) => pct(v, 2) }, { k: "test_acc", t: "TEST acc", f: (v) => pct(v, 2) }, { k: "test_f1", t: "TEST F1", f: (v) => pct(v, 2) },
  { k: "selection_time_s", t: "selection s", f: (v) => v.toFixed(1) }, { k: "n_handcrafted", t: "#handcrafted" }, { k: "n_transformer", t: "#transformer" }, { k: "n_bovw", t: "#BoVW" }, { k: "chosen_on_val", t: "chosen on VAL", f: (v) => (v ? "✓" : "") }], { hl: (r) => r.chosen_on_val });
$("#t14Note").innerHTML = `<div class="note"><b>تفسير Table 1.4:</b> اتختار <b>k = ${kChosen.k}</b> على VAL (${pct(kChosen.val_acc, 2)})، والـ TEST بتاعه ${pct(kChosen.test_acc, 2)}. يعني لما شلنا ${allD - kChosen.k} عمود من ${allD} (${(100 * (1 - kChosen.k / allD)).toFixed(1)}%)، الـ accuracy <b>زادت</b> من ${pct(T12.all.knn_test_acc)} (ALL) لـ ${pct(kChosen.test_acc)}، وده قريب من الـ transformer الكامل (${pct(T12.transformer.knn_test_acc)}). والـ prediction أسرع بكتير (${kChosen.predict_ms_per_image.toFixed(3)} ms مقابل ${T12.all.knn_predict_ms_per_image.toFixed(3)} ms للصورة). الـ accuracy بتزيد مع k لحد 100، فممكن k أكبر يقرّبنا أكتر، بس الدكتور حدد {20، 50، 100}.</div>`;
const cmOpts = []; ["transformer", "all", "handcrafted", "bovw"].forEach((s) => ["test", "val"].forEach((sp) => cmOpts.push([s, sp])));
$("#cmTabs").innerHTML = cmOpts.map(([s, sp]) => `<button>${LBL[s]} · ${sp.toUpperCase()}</button>`).join("");
document.querySelectorAll("#cmTabs button").forEach((b, i) => (b.onclick = () => { document.querySelectorAll("#cmTabs button").forEach((x, j) => x.classList.toggle("on", i === j)); $("#cmImg").src = `assets/fig6_confusion_${cmOpts[i][0]}_${cmOpts[i][1]}.png`; }));
document.querySelector("#cmTabs button").click();
const G = D.gap;
$("#gapNote").innerHTML = `<div class="warn">الـ handcrafted features على VAL أعلى من TEST بحوالي الضعف (مثلاً Colour: VAL ${pct(G.color.val_1nn_acc)} وTEST ${pct(G.color.test_1nn_acc)})، أما الـ Swin-T فثابت (${pct(G.transformer.val_1nn_acc)} و${pct(G.transformer.test_1nn_acc)}). دورنا على السبب ولقيناه في <b>طريقة تقسيم الداتا الرسمية</b>: قوايم trainval وtest الرسمية متقسمة <b>blocks من أرقام متتالية</b> (مثلاً Abyssinian 1–9 في test و10–19 في trainval). الأرقام المتتالية غالباً من نفس جلسة التصوير، يعني نفس الحيوان ونفس الخلفية ونفس الإضاءة. الـ VAL بتاعنا جزء عشوائي من trainval، فصورة VAL غالباً ليها "أخت" في TRAIN (رقم ±3)، وصور TEST ملهاش.
<br><b>الدليل:</b> من صور VAL اللي الـ 1-NN جابها صح باستخدام Colour، ${pct(G.color.sibling_share_of_correct, 0)} كان أقرب جار ليها "أخت" (رقمها ±3)، والمتوقع بالصدفة ${pct(G.color.chance_sibling_share, 0)} بس. اللون والـ texture بيلقطوا الخلفية والإضاءة المشتركة، والـ transformer أقل تأثراً.
<br><b>النتيجة:</b> الـ VAL متفائل بالنسبة للـ low-level features، وده بيأثر على <i>قيمة</i> الأرقام مش على <i>القرارات</i>. ورغم كده التزمنا بالقاعدة: TEST مستخدمش في أي اختيار. التحليل ده في <code>src/milestone1/analysis_val_test_gap.py</code>.</div>`;
table("#tbl-gap", Object.entries(G).map(([k, v]) => ({ set: LBL[k], ...v })), [{ k: "set", t: "feature set" }, { k: "val_1nn_acc", t: "VAL 1-NN", f: (v) => pct(v) }, { k: "test_1nn_acc", t: "TEST 1-NN", f: (v) => pct(v) }, { k: "sibling_share_of_correct", t: "correct VAL hits whose neighbour is a ±3 sibling", f: (v) => pct(v, 0) }, { k: "chance_sibling_share", t: "chance", f: (v) => pct(v, 0) }]);

/* ---------- 12 cost */
$("#hw").textContent = D.t15[0].hardware + ` · Python ${D.hardware.python} · torch ${D.hardware.torch} · numpy ${D.hardware.numpy}`;
table("#tbl-15", D.t15, [{ k: "category", t: "category" }, { k: "item", t: "item" }, { k: "time_per_image_ms", t: "extraction ms/img", f: (v) => (v == null ? "–" : v.toFixed(2)) }, { k: "memory_mb", t: "memory MB", f: (v) => v.toFixed(2) },
  { k: "selection_time_s", t: "selection s", f: (v) => (v == null ? "–" : v.toFixed(1)) }, { k: "predict_ms_per_image", t: "predict ms/img", f: (v) => (v == null ? "–" : v.toFixed(3)) }, { k: "memory_note", t: "memory = ?" }]);

/* ---------- 13 conclusions */
const hcBest = ["color", "lbp", "glcm", "hog", "pooled_hog"].reduce((a, b) => (T12[b].knn_test_acc > T12[a].knn_test_acc ? b : a));
$("#conclusions").innerHTML = `<ol>
<li><b>أحسن representation:</b> الـ ${LBL[best.feature_set]} بـ ${best.feature_count} feature و${best.knn_distance} K=${best.knn_K}، والنتيجة <b>${pct(best.knn_test_acc)} TEST accuracy</b> و${pct(best.knn_test_f1)} macro-F1. وأقرب حاجة ليه mRMR k=${kChosen.k} (${pct(kChosen.test_acc)}).</li>
<li><b>الـ handcrafted:</b> أحسن family لوحدها على TEST هي ${LBL[hcBest]} (${pct(T12[hcBest].knn_test_acc)})، والخمسة مع بعض ${pct(T12.handcrafted.knn_test_acc)}. ده حوالي 4 أضعاف الـ chance (2.7%)، بس بعيد جداً عن الـ deep features.</li>
<li><b>Classifier:</b> الـ cosine كسب في ${cosWins.length} من 9 feature sets. الـ K المختار بيختلف (من 3 لـ 15). الـ features القوية (Swin-T) بتحب K صغير، والضعيفة (HOG وBoVW وhandcrafted) بتحب K كبير عشان تقلل الـ noise.</li>
<li><b>الـ preprocessing:</b> مفيش filter ولا contrast ولا normalisation حسّن الـ VAL. 64×64 كان زي 128×128 تقريباً (+1 صورة) وأرخص ${(base.time_per_image_ms / T11.R2.time_per_image_ms).toFixed(1)} مرات، فاتاخد.</li>
<li><b>الـ mRMR:</b> اختار أعمدة transformer بس. ${kChosen.k} عمود بيدّوا ${pct(kChosen.test_acc)}، وده أحسن من ALL كله (${pct(T12.all.knn_test_acc)}). يعني الأعمدة الضعيفة في K-NN بتضر مش بس مبتفيدش.</li>
<li><b>Accuracy مقابل cost:</b> الـ Swin-T أبطأ في الـ extraction (${(1000 * TM.time_per_image_s).toFixed(0)} ms للصورة على CPU مقابل ${D.hc_cost.handcrafted_total_per_image_s ? (1000 * D.hc_cost.handcrafted_total_per_image_s).toFixed(1) : "?"} ms للـ handcrafted)، وبيحتاج weights حجمها ${TM.weights_file_mb.toFixed(0)} MB، بس الـ prediction بتاعه أسرع لأن عدد الـ features أقل، والـ accuracy أعلى بأكتر من 8 أضعاف.</li>
<li><b>Limitations:</b> (أ) الـ VAL متفائل للـ low-level features بسبب تقسيم الداتا الرسمي (قسم 11). (ب) الـ VAL فيه 736 صورة بس، فالـ standard error حوالي ±1.3 نقطة، وفروق أقل من كده بين الـ settings مش موثوقة. (ج) الـ tuning بتاع الـ descriptors كان coordinate search (parameter واحد في المرة) مش grid كامل. (د) اختيار Swin-T مبني على أرقام منشورة، مش تجربة على VAL. (هـ) الأوقات اتقاست على cloud CPU (4 cores)، مش على لابتوب الفريق.</li>
</ol>`;

/* ---------- 14 audit */
table("#tbl-audit", D.audit, [{ k: "requirement", t: "Requirement" }, { k: "implemented", t: "Implemented", f: (v, r) => (v ? '<span class="ok">✓</span> ' : '<span class="no">✗</span> ') + `<code>${r.code}</code>` },
  { k: "tested", t: "Tested", f: (v, r) => (v ? '<span class="ok">✓</span> ' : "– ") + (r.test !== "-" ? `<code>${r.test}</code>` : "") }, { k: "output_saved", t: "Output saved", f: (v, r) => (v ? '<span class="ok">✓</span> ' : '<span class="no">✗</span> ') + `<code>${r.output}</code>` }, { k: "html_documented", t: "HTML", f: (v, r) => (v ? '<span class="ok">✓</span> §' + r.section : "") }]);
document.querySelectorAll("#tbl-audit td").forEach((td) => (td.style.whiteSpace = "normal"));

/* ---------- 15 function explanations */
const FUN = [
  ["splitting.stratified_split(labels, val_ratio, seed)", "تقسيم الـ trainval لـ TRAIN/VAL جوه كل breed", "labels (N,)", "train_pos, val_pos", "val_ratio=0.2, seed=42", "لكل class c: shuffle وبعدين أول round(0.2·n_c) يروحوا VAL", "100 صورة لـ breed ← 20 VAL و80 TRAIN", "إنك تعمل split من غير stratify، أو بـ seed مختلف في كل تشغيل", "index files ← كل المراحل"],
  ["preprocessing.convolve2d(img, kernel)", "correlation ثنائي الأبعاد من الصفر", "صورة 2D، وkernel k×k", "صورة بنفس الحجم", "–", "out = Σ kernel·window، مع reflect padding", "delta kernel ← نفس الصورة (موجود في test)", "إنك تنسى الـ padding فالصورة تصغر، أو تعمل loop على البكسلات (بطيء جداً)", "mean وGaussian filters"],
  ["preprocessing.equalize_channel(ch)", "histogram equalisation", "channel uint8", "channel uint8", "–", "T(v) = (cdf(v) − cdf_min)/(N − cdf_min)·255", "قيم 100..140 ← 0..255", "إنك تطبقه على RGB منفصلين فالألوان تبوظ، أو تنسى حالة الصورة الثابتة", "hist_equalize (V channel)"],
  ["color_features.color_features(rgb)", "Family A", "صورة RGB", `vector بـ ${24 + 3 * FC.RGB_HIST_BINS + FC.HUE_HIST_BINS} رقم`, `RGB bins=${FC.RGB_HIST_BINS}, hue bins=${FC.HUE_HIST_BINS}`, "moments لكل channel + histograms متعملها normalise", "[1,2,3,4] ← mean 2.5 وskew 0", "القسمة على σ=0، أو إن الـ hue في OpenCV من 0 لـ 179 مش 0 لـ 359", "X_COLOR"],
  ["lbp.lbp_codes(gray, P, R)", "uniform LBP code لكل بكسل", "صورة grey", "matrix بـ bin indices", `P=${FC.LBP_NEIGHBORS}, R=${FC.LBP_RADIUS}`, "s(g_p − g_c)·2^p ← lookup table للـ uniform", "صورة ثابتة ← كلها 11111111", "إنك تحسب الـ lookup table لكل صورة (بطيء، بقى cached)، أو تنسى الـ bilinear interpolation", "lbp_features ← X_LBP"],
  ["glcm.glcm(q, dy, dx, L) + glcm_stats(P)", "co-occurrence matrix + 5 statistics", "صورة متعملها quantize", "L×L ثم 5 أرقام", `L=${FC.GLCM_GRAY_LEVELS}, d=[${FC.GLCM_DISTANCES}]`, "bincount(i·L+j) ← C+Cᵀ ← normalise", "3×3 مثال في test_glcm", "إنك تنسى تعملها symmetric، أو تخلي الـ L=256 فتبقى matrix فاضية تقريباً", "X_GLCM"],
  ["hog.cell_histograms / block_tensor / l2_hys", "HOG", "صورة grey", "blocks بعد الـ normalisation", `cell=${FC.HOG_CELL_SIZE}, block=${FC.HOG_BLOCK_SIZE}, bins=${FC.HOG_ORIENTATION_BINS}`, "gradients ← votes بـ interpolation ← L2-Hys", "حافة رأسية ← bin 0°", "إنك تستخدم signed orientation (0..360) أو تنسى الـ clip عند 0.2", "X_HOG و pooled HOG"],
  ["pooled_hog.pooled_hog_features", "HOG أصغر", "HOG blocks", `${FC.HOG_POOLING_GRID ** 2 * FC.HOG_ORIENTATION_BINS} رقم`, `grid=${FC.HOG_POOLING_GRID}, mean`, "متوسط الـ cells ← mean على مناطق ← L2", "1764 ← 144", "إنك تحسب HOG مرتين (احنا بنعيد استخدام الـ blocks)", "X_POOLED_HOG"],
  ["transformer.build_model / extract", "Swin-T frozen", "صور 224 uint8", "N×768", "batch 32", "normalise ← forward من غير head ← pool", "صورة ← 768 رقم", "إنك تنسى eval() أو no_grad، أو تنسى ImageNet normalisation، أو تسيب الـ head", "X_TRANSFORMER"],
  ["bovw.vocabulary_sample / fit_vocabulary / encode", "BoVW", "SIFT descriptors", "N×V", `≤200/صورة, V=${Vsel}`, "k-means على TRAIN ← أقرب word ← histogram L1", "3 descriptors ← [1/3, 2/3]", "إنك تبني الـ vocabulary من VAL/TEST (leakage)، أو تشيل صور مفيهاش keypoints", "X_BOVW"],
  ["feature_builder.concat_checked", "horizontal concatenation آمن", "list of matrices + ids", "matrix أعرض", "–", "np.hstack بعد ما يتأكد إن الـ ids متطابقة", "3×2 + 3×4 ← 3×6", "إنك تلزق matrices متخزنة بترتيب صور مختلف", "X_HANDCRAFTED و X_ALL"],
  ["feature_selection.mrmr_select", "mRMR (library)", "X_train, y_train, k", "k indices", "relevance=f, redundancy=c, ratio", "greedy: F / mean|corr|", "3241 ← 100 عمود", "إنك تعمل fit على VAL/TEST، أو تستخدم الـ scores بدل القيم الأصلية", "X_MRMR_k"],
  ["scaling.Standardizer", "z-score بإحصائيات TRAIN", "X_train", "mean_ و std_", "–", "(x − μ_TRAIN)/σ_TRAIN، وσ=0 ← 1", "العمود الثابت ← أصفار", "إنك تحسب μ وσ لـ VAL/TEST لوحدهم (leakage)", "KNN"],
  ["distances.euclidean / cosine", "مسافات vectorised", "Q (n×D), T (m×D)", "n×m", "–", "‖q‖²+‖t‖²−2q·t ؛ 1 − q̂·t̂", "متطابقة مع loop في test", "قيم سالبة صغيرة تحت الجذر (بنعمل clip لـ 0)", "KNN.neighbours"],
  ["knn.KNN.vote", "majority vote + tie-break", "labels الجيران (n×K)", "predictions (n,)", "K", "counts ← أعلى ← لو تعادل: أقرب جار من الـ classes المتعادلة", "2 ضد 2 ← class أقرب جار", "إنك تختار أصغر label في التعادل بدل أقرب جار", "metrics"],
  ["evaluation.macro_f1", "macro-F1", "y, p", "رقم", "37 classes", "متوسط F1 لكل class", "[0,0,1,1] vs [0,1,1,1] ← 0.733", "إنك تحسب micro-F1 (اللي بيساوي الـ accuracy)", "Tables 1.2–1.4"],
];
$("#funcs").innerHTML = FUN.map((f) => `<details><summary class="en" style="text-align:left">${f[0]}</summary><table class="mtable"><tbody>
<tr><td>Purpose</td><td>${f[1]}</td></tr><tr><td>Inputs</td><td>${f[2]}</td></tr><tr><td>Outputs</td><td>${f[3]}</td></tr><tr><td>Parameters</td><td class="en">${f[4]}</td></tr>
<tr><td>Math / steps</td><td>${f[5]}</td></tr><tr><td>Example</td><td>${f[6]}</td></tr><tr><td>Common mistakes</td><td>${f[7]}</td></tr><tr><td>Next stage</td><td>${f[8]}</td></tr></tbody></table></details>`).join("");

/* ---------- nav highlight */
const links = [...document.querySelectorAll("nav.side a")];
const obs = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) links.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === "#" + e.target.id)); }), { rootMargin: "-40% 0px -55% 0px" });
document.querySelectorAll("section").forEach((s) => obs.observe(s));
})();
