// FairPrice front end: no build step, no framework.
"use strict";

const $ = (id) => document.getElementById(id);
const fmt = (v) => (v == null || !isFinite(v)) ? "–" : "$" + Math.round(v).toLocaleString("en-US");
const pct = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d) + "%";
const CONDITION = ["visible body damage", "rust", "lifted / off-road stance", "aftermarket wheels", "dirty / muddy"];
const SELECTS = ["body_type", "wheel_system", "fuel_type", "transmission", "engine_type", "listing_color"];
const PRETTY = { A: "Automatic", M: "Manual", CVT: "CVT", "Dual Clutch": "Dual clutch" };

let META = null, RESULT = null, MODE = "market_2020", photos = [], exampleIdx = 0, showAllOpts = false;
const selectedOpts = new Set();

// ------------------------------------------------------------------ setup
async function init() {
  try {
    META = await (await fetch("/api/meta")).json();
  } catch (e) {
    return notice("The local server isn't responding. Start it with <code>python app.py</code>.");
  }
  if (!META.ready) {
    notice("No trained model yet. Run <code>python run_all.py --smoke</code> for a 3-minute demo model, " +
           "or <code>python run_all.py</code> for the real one, then reload this page.");
    $("go").disabled = true;
    return;
  }
  const c = META.card;
  if (c.synthetic || META.smoke) {
    notice("Demo model trained on <strong>synthetic</strong> smoke-test data. The numbers are not real prices.");
  }
  const window_ = c.data_window ? ` (${monthYear(c.data_window[0])} to ${monthYear(c.data_window[1])})` : "";
  $("cardLine").textContent = `Trained on ${c.n_train.toLocaleString()} listings${window_}. ` +
    `Median error ${c.median_ape_full.toFixed(1)}%.`;
  const makes = Object.keys(META.dropdown).sort();
  $("makes").innerHTML = makes.map((m) => `<option value="${esc(m)}">`).join("");
  for (const s of SELECTS) {
    const vals = (META.categories[s] || []).slice().sort();
    $(s).innerHTML = `<option value="">Unknown</option>` +
      vals.map((v) => `<option value="${esc(v)}">${esc(PRETTY[v] || titleCase(v))}</option>`).join("");
  }
  $("state").innerHTML += META.states.map((s) => `<option>${s}</option>`).join("");
  renderOptionChips();
  if (!META.n_examples) $("example").hidden = true;
}

function monthYear(s) {
  const d = new Date(s.replace(" ", "T"));
  return isNaN(d) ? s : d.toLocaleString("en-US", { month: "short", year: "numeric" });
}
function titleCase(s) { return (s.length <= 3 || s !== s.toUpperCase()) ? s : s.charAt(0) + s.slice(1).toLowerCase(); }
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function notice(html) { $("notice").innerHTML = html; $("notice").hidden = false; }

$("make_name").addEventListener("input", () => {
  const models = Object.keys(META?.dropdown?.[$("make_name").value] || {}).sort();
  $("models").innerHTML = models.map((m) => `<option value="${esc(m)}">`).join("");
});
$("model_name").addEventListener("input", () => {
  const trims = META?.dropdown?.[$("make_name").value]?.[$("model_name").value] || [];
  $("trims").innerHTML = trims.map((t) => `<option value="${esc(t)}">`).join("");
});

function renderOptionChips() {
  const all = META.options || [];
  const shown = showAllOpts ? all : all.slice(0, 14);
  $("optionChips").innerHTML = shown.map((o) =>
    `<button type="button" class="chip" aria-pressed="${selectedOpts.has(o)}" data-opt="${esc(o)}">${esc(o)}</button>`).join("");
  $("moreOpts").hidden = all.length <= 14;
  $("moreOpts").textContent = showAllOpts ? "Show fewer options" : `Show all ${all.length} options`;
}
$("optionChips").addEventListener("click", (e) => {
  const b = e.target.closest(".chip"); if (!b) return;
  const o = b.dataset.opt;
  selectedOpts.has(o) ? selectedOpts.delete(o) : selectedOpts.add(o);
  b.setAttribute("aria-pressed", selectedOpts.has(o));
});
$("moreOpts").addEventListener("click", () => { showAllOpts = !showAllOpts; renderOptionChips(); });

// ------------------------------------------------------------------ photos
function addFiles(files) {
  for (const f of files) {
    if (!f.type.startsWith("image/") || photos.length >= 12) continue;
    photos.push({ file: f, url: URL.createObjectURL(f), tag: "" });
  }
  renderThumbs();
}
function renderThumbs() {
  $("thumbs").innerHTML = photos.map((p, i) =>
    `<li><img src="${p.url}" alt="Photo ${i + 1}"><button type="button" class="rm" data-i="${i}" aria-label="Remove photo ${i + 1}">×</button>` +
    `<span class="tag">${esc(p.tag)}</span></li>`).join("");
}
$("photos").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
$("thumbs").addEventListener("click", (e) => {
  const b = e.target.closest(".rm"); if (!b) return;
  const [p] = photos.splice(+b.dataset.i, 1); URL.revokeObjectURL(p.url); renderThumbs();
});
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

// ------------------------------------------------------------------ form
function collect() {
  const v = (id) => $(id).value.trim();
  const yn = (id) => ({ yes: true, no: false }[v(id)] ?? null);
  return {
    make_name: v("make_name"), model_name: v("model_name"), trim_name: v("trim_name"),
    year: v("year"), mileage: v("mileage"), horsepower: v("horsepower"),
    body_type: v("body_type"), wheel_system: v("wheel_system"), fuel_type: v("fuel_type"),
    transmission: v("transmission"), engine_type: v("engine_type"), listing_color: v("listing_color"),
    title_status: v("title_status"), has_accidents: yn("has_accidents"), frame_damaged: yn("frame_damaged"),
    owner_count: v("owner_count"), is_cpo: $("is_cpo").checked, fleet: $("fleet").checked, isCab: $("isCab").checked,
    options: [...selectedOpts], description: $("description").value, asking_price: v("asking_price"),
    state: v("state"), franchise_dealer: yn("franchise_dealer"),
    ...(EXAMPLE_EXTRA || {}),
  };
}

// Fields an example listing has but the form does not ask for (location, detailed specs). Sent only while the
// form still shows that example, so an example reproduces the model's own prediction for it.
let EXAMPLE_EXTRA = null;
const HIDDEN_EXAMPLE_FIELDS = ["latitude", "longitude", "engine_displacement", "torque_lbft", "city_fuel_economy",
  "highway_fuel_economy", "maximum_seating", "fuel_tank_gal", "seller_rating", "length_in", "width_in", "height_in", "wheelbase_in"];
["make_name", "model_name", "trim_name", "year", "state"].forEach((id) =>
  $(id).addEventListener("input", (e) => { if (e.isTrusted) EXAMPLE_EXTRA = null; }));

function validate(L) {
  const missing = [];
  for (const [id, name] of [["make_name", "make"], ["model_name", "model"], ["year", "year"], ["mileage", "mileage"]]) {
    const bad = !L[id];
    $(id).setAttribute("aria-invalid", bad);
    if (bad) missing.push(name);
  }
  return missing.length ? `Add the ${missing.join(", ")} to get an estimate.` : "";
}

$("listingForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const L = collect();
  const err = validate(L);
  $("formErr").textContent = err;
  if (err) return;
  const fd = new FormData();
  fd.append("listing", JSON.stringify(L));
  photos.forEach((p) => fd.append("photos", p.file, p.file.name || "photo.jpg"));
  $("go").disabled = true; $("go").textContent = photos.length ? "Reading photos and estimating…" : "Estimating…";
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    const out = await r.json();
    if (!r.ok) throw new Error(out.error || `Server error ${r.status}`);
    RESULT = out;
    tagThumbs(out);
    render();
    if (window.innerWidth < 900) $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  } catch (ex) {
    $("formErr").textContent = ex.message;
  } finally {
    $("go").disabled = false; $("go").textContent = "Estimate price";
  }
});

$("listingForm").addEventListener("reset", () => {
  photos.forEach((p) => URL.revokeObjectURL(p.url)); photos = []; renderThumbs();
  selectedOpts.clear(); renderOptionChips(); RESULT = null;
  $("filled").hidden = true; $("empty").hidden = false; $("formErr").textContent = "";
  EXAMPLE_EXTRA = null;
});

$("example").addEventListener("click", async () => {
  const r = await fetch(`/api/example?i=${exampleIdx++}`);
  if (!r.ok) return;
  const ex = await r.json();
  $("listingForm").reset();
  const set = (id, val) => { if (val != null && $(id)) $(id).value = typeof val === "number" ? Math.round(val * 10) / 10 : val; };
  ["make_name", "model_name", "trim_name", "year", "mileage", "horsepower", "owner_count", "description"].forEach((k) => set(k, ex[k]));
  SELECTS.concat(["title_status"]).forEach((k) => set(k, ex[k] ?? ""));
  set("asking_price", Math.round(ex.asking_price));
  const yn = (x) => x == null ? "" : x ? "yes" : "no";
  set("has_accidents", yn(ex.has_accidents)); set("frame_damaged", yn(ex.frame_damaged)); set("franchise_dealer", yn(ex.franchise_dealer));
  $("is_cpo").checked = !!ex.is_cpo; $("fleet").checked = !!ex.fleet; $("isCab").checked = !!ex.isCab;
  (ex.options || []).forEach((o) => selectedOpts.add(o));
  showAllOpts = true; renderOptionChips();
  $("make_name").dispatchEvent(new Event("input")); $("model_name").dispatchEvent(new Event("input"));
  EXAMPLE_EXTRA = Object.fromEntries(HIDDEN_EXAMPLE_FIELDS.filter((k) => ex[k] != null).map((k) => [k, ex[k]]));
  if (ex.has_photo) {
    const b = await (await fetch(`/api/photo/${ex.listing_id}`)).blob();
    addFiles([new File([b], `${ex.listing_id}.jpg`, { type: "image/jpeg" })]);
  }
  $("listingForm").requestSubmit();
});

function tagThumbs(out) {
  const per = out.photo?.per_photo || [];
  const names = { img_zs_damage: "damage", img_zs_rust: "rust", img_zs_lifted: "lifted", img_zs_custom_wheels: "custom wheels",
                  img_zs_interior: "interior", img_zs_not_a_car: "no car" };
  photos.forEach((p, i) => {
    const s = per[i] || {};
    const hits = Object.entries(names).filter(([k]) => s[k] >= 0.6).map(([k, n]) => `${n} ${s[k].toFixed(2)}`);
    p.tag = per[i] ? (hits.join(", ") || "nothing flagged") : "";
  });
  renderThumbs();
}

// ------------------------------------------------------------------ results
document.querySelector(".mode").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  MODE = b.dataset.mode;
  document.querySelectorAll(".mode button").forEach((x) => x.setAttribute("aria-checked", x === b));
  render();
});

function render() {
  if (!RESULT) return;
  const R = RESULT, E = R.estimate[MODE];
  $("empty").hidden = true; $("filled").hidden = false;
  const f = R.market_factor;
  $("modeNote").textContent = MODE === "market_2020"
    ? "Prices at the time the training listings were collected (2020)."
    : (f && Math.abs(f - 1) > 1e-6
        ? `Treats the car at its age today (${E.age_years.toFixed(1)} years) and scales by the market index ×${f.toFixed(3)}.`
        : `Treats the car at its age today (${E.age_years.toFixed(1)} years) but keeps 2020 price levels. Set app.market_factor in config.toml to index to today's market.`);
  $("price").textContent = fmt(E.price);
  $("range").innerHTML = `80% range <strong>${fmt(E.lo80)} to ${fmt(E.hi80)}</strong><br>` +
    `<span class="muted">90% range ${fmt(E.lo90)} to ${fmt(E.hi90)}</span>`;
  drawGauge(E, R.asking_price);
  renderVerdict(E, R.asking_price);
  renderReasons(R.reasons);
  renderPhoto(R.photo);
  renderText(R.text_flags);
  $("compare").textContent = `Median 2020 price for this make, model and year: ${fmt(R.baseline_median_mmy)}. ` +
    `This simple lookup is the baseline the model is compared against.`;
  $("warnings").innerHTML = (R.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
  const c = R.card;
  const cov = (x) => x == null ? "–" : (x * 100).toFixed(1) + "%";
  const mname = { absolute: "split conformal", normalized: "normalized conformal", cqr: "conformalized quantile regression", mondrian: "Mondrian conformalized quantile regression" }[R.method] || R.method;
  $("fine").textContent = `Ranges come from ${mname}. On held-out listings, the 80% range contained the listed price ` +
    `${cov(c.coverage80)} of the time and the 90% range ${cov(c.coverage90)}. Point estimate: gradient-boosted trees ` +
    `(${c.backend}) using specs, history and the description (${c.text_encoder})` +
    (META.photo_in_model ? ` plus photos (${c.image_encoder}).` : `. This model was trained without photo features, so photos do not change the price.`);
}

function niceStep(span) {
  const raw = span / 6, p = Math.pow(10, Math.floor(Math.log10(raw)));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw);
}

function drawGauge(E, ask) {
  const svg = $("gauge"), W = 520, x0 = 22, x1 = 498;
  const vals = [E.lo90, E.hi90, E.price].concat(ask ? [ask] : []);
  let d0 = Math.min(...vals), d1 = Math.max(...vals);
  const pad = (d1 - d0) * 0.12; d0 = Math.max(0, d0 - pad); d1 = d1 + pad;
  const X = (v) => x0 + (v - d0) / (d1 - d0) * (x1 - x0);
  const step = niceStep(d1 - d0);
  let ticks = "";
  for (let t = Math.ceil(d0 / step) * step; t <= d1; t += step) {
    ticks += `<line x1="${X(t)}" x2="${X(t)}" y1="64" y2="71" stroke="#8a949d" stroke-width="1"/>` +
             `<text x="${X(t)}" y="85" text-anchor="middle">${t >= 1000 ? "$" + (t / 1000).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "k" : "$" + t}</text>`;
  }
  const clampX = (x, w) => Math.min(Math.max(x, x0 + w / 2), x1 - w / 2);
  const fairLbl = `Fair ${fmt(E.price)}`;
  let g = `<title id="gaugeTitle">Fair price ${fmt(E.price)}, 80% range ${fmt(E.lo80)} to ${fmt(E.hi80)}${ask ? ", asking " + fmt(ask) : ""}</title>` +
    `<rect x="${x0}" y="44" width="${x1 - x0}" height="20" rx="3" fill="#eef1f3"/>` +
    `<rect x="${X(E.lo90)}" y="44" width="${X(E.hi90) - X(E.lo90)}" height="20" fill="#ffe9a8"/>` +
    `<rect x="${X(E.lo80)}" y="44" width="${X(E.hi80) - X(E.lo80)}" height="20" fill="#ffc72c"/>` +
    ticks +
    `<line x1="${X(E.price)}" x2="${X(E.price)}" y1="36" y2="66" stroke="#1c2126" stroke-width="2.5"/>` +
    `<text class="lbl" x="${clampX(X(E.price), fairLbl.length * 7)}" y="29" text-anchor="middle">${fairLbl}</text>`;
  if (ask) {
    const ax = X(ask), lbl = `Asking ${fmt(ask)}`;
    g += `<g class="needle" style="transform: translateX(${ax - x0}px)">` +
         `<path d="M ${x0} 66 l -7 12 h 14 z" fill="#1c2126"/>` +
         `<line x1="${x0}" x2="${x0}" y1="44" y2="66" stroke="#1c2126" stroke-width="1.2" stroke-dasharray="3 2"/></g>` +
         `<text class="lbl" x="${clampX(ax, lbl.length * 7)}" y="110" text-anchor="middle">${lbl}</text>`;
  }
  g += `<text x="${x0}" y="14" text-anchor="start">yellow: 80% range</text><text x="${x1}" y="14" text-anchor="end">pale: 90% range</text>`;
  svg.innerHTML = g;
  // single orchestrated motion: the asking-price needle slides in from the left edge
  const n = svg.querySelector(".needle");
  if (n && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const target = n.style.transform; n.style.transform = "translateX(0px)";
    requestAnimationFrame(() => requestAnimationFrame(() => { n.style.transform = target; }));
  }
}

const ICONS = {
  under: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20 4 10h5V4h6v6h5z" fill="currentColor"/></svg>',
  fair: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="m9.5 16.6-4.6-4.6-1.6 1.6 6.2 6.2L21.3 8 19.7 6.4z" fill="currentColor"/></svg>',
  over: '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4 20 14h-5v6H9v-6H4z" fill="currentColor"/></svg>',
};
function renderVerdict(E, ask) {
  const el = $("verdict");
  if (!ask || !E.verdict) { el.hidden = true; return; }
  const words = { under: "Underpriced", fair: "Fairly priced", over: "Overpriced" };
  const d = E.ask_vs_fair_pct;
  const rel = `Asking is ${Math.abs(d).toFixed(1)}% ${d >= 0 ? "above" : "below"} the fair price`;
  const why = { under: "and below the 80% range. Check the history and photos for a reason.",
                fair: "and inside the 80% range.", over: "and above the 80% range. There is room to negotiate." }[E.verdict];
  el.className = `verdict ${E.verdict}`;
  el.innerHTML = `${ICONS[E.verdict]}<span class="v">${words[E.verdict]}</span><span class="txt">${rel} ${why}</span>`;
  el.hidden = false;
}

function renderReasons(rs) {
  const max = Math.max(0.05, ...rs.map((r) => Math.abs(r.log_effect)));
  $("reasons").innerHTML = rs.map((r) => {
    const w = Math.min(50, Math.abs(r.log_effect) / max * 50);
    const cls = r.log_effect >= 0 ? "pos" : "neg";
    return `<li><span>${esc(r.label)}</span><span class="rbar" aria-hidden="true"><span class="${cls}" style="width:${w}%"></span></span>` +
           `<span class="rpct">${pct(r.pct)}</span></li>`;
  }).join("");
}

function renderPhoto(P) {
  const s = P?.scores || {};
  const rows = CONDITION.filter((k) => s[k] != null);
  $("photoBlock").hidden = rows.length === 0;
  $("photoScores").innerHTML = rows.map((k) => {
    const v = s[k];
    return `<li class="${v >= 0.6 ? "hi" : ""}"><span>${esc(k)}</span><span class="sbar" aria-hidden="true"><span style="width:${(v * 100).toFixed(0)}%"></span></span>` +
           `<span class="rpct">${v.toFixed(2)}</span></li>`;
  }).join("");
  $("photoUse").textContent = rows.length
    ? "Zero-shot probabilities from the photo model (highest across your exterior photos). " +
      (P.used_in_price ? "The photo features feed the price model." : "Shown for information; this model was trained without photo features.")
    : "";
}

function renderText(flags) {
  $("textBlock").hidden = !flags || !flags.length;
  $("textFlags").innerHTML = (flags || []).map((f) => `<li>${esc(f)}</li>`).join("");
}

init();
