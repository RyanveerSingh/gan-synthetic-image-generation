// app.js - all frontend logic. Plain JavaScript, no frameworks.
//
// Pattern used everywhere:
//   1. read + validate the form inputs in the browser (quick feedback)
//   2. call the backend with fetch() on a RELATIVE url ("/api/...") so the page
//      works on any host (localhost, Hugging Face, Render...)
//   3. show the result, or show data.error if the server rejected the request
//      (the server ALWAYS validates again - never trust the client).

// ---------------------------------------------------------------- small helpers
const $ = (id) => document.getElementById(id);

function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }

function showError(el, message) {
  el.textContent = message;
  show(el);
}

// POST JSON to the API and return the parsed response.
// Throws an Error with the server's readable message if the status is not 2xx.
async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return handleResponse(res);
}

async function getJSON(url) {
  return handleResponse(await fetch(url));
}

async function handleResponse(res) {
  let data = null;
  try { data = await res.json(); } catch (_) { /* response was not JSON */ }
  if (!res.ok) {
    // our backend sends {"error": "..."} for every failure (422, 503, 500...)
    const msg = (data && data.error) || `Request failed (HTTP ${res.status})`;
    throw new Error(msg);
  }
  return data;
}

// Read an optional integer input. Returns null if empty, NaN if invalid.
function readOptionalInt(input) {
  const v = input.value.trim();
  if (v === "") return null;
  const n = Number(v);
  return Number.isInteger(n) ? n : NaN;
}

// Client-side check: returns an error message, or "" if the value is fine.
function checkInt(name, value, min, max) {
  if (Number.isNaN(value) || !Number.isInteger(value)) return `${name} must be a whole number.`;
  if (value < min || value > max) return `${name} must be between ${min} and ${max}.`;
  return "";
}

// Run an async task with a spinner + disabled button + error box.
async function withLoading(loadingEl, errorEl, button, task) {
  hide(errorEl);
  show(loadingEl);
  if (button) button.disabled = true;
  try {
    await task();
  } catch (err) {
    showError(errorEl, err.message);   // network errors and API errors end up here
  } finally {
    hide(loadingEl);
    if (button) button.disabled = false;
  }
}

const MAX_SEED = 2147483647;   // same limit as the backend (2^31 - 1)
let CLASSES = [];              // filled from GET /api/classes

// ---------------------------------------------------------------- startup
async function init() {
  // 1. server / model status
  try {
    const h = await getJSON("/api/health");
    const s = $("status");
    if (h.model_loaded) {
      s.textContent = `Model loaded (${h.variant || "generator"}, ${h.device})`;
      s.className = "status ok";
    } else {
      s.textContent = "Model NOT loaded - generation disabled";
      s.className = "status bad";
    }
  } catch (err) {
    $("status").textContent = "Server unreachable";
    $("status").className = "status bad";
  }

  // 2. class list -> fill the three dropdowns
  try {
    CLASSES = await getJSON("/api/classes");
    for (const sel of [$("class-select"), $("interp-class"), $("dl-class")]) {
      for (const c of CLASSES) {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = `${c.id} - ${c.name}`;
        sel.appendChild(opt);
      }
    }
    $("class-select").value = 7;   // start on "Sneaker" - a nice-looking class
  } catch (err) {
    showError($("gen-error"), "Could not load classes: " + err.message);
  }

  // 3. metrics panel
  loadMetrics();
}

// ---------------------------------------------------------------- live slider labels
$("num-images").addEventListener("input", (e) => ($("num-value").textContent = e.target.value));
$("truncation").addEventListener("input", (e) => ($("trunc-value").textContent = Number(e.target.value).toFixed(2)));
$("steps").addEventListener("input", (e) => ($("steps-value").textContent = e.target.value));
$("random-seed").addEventListener("click", () => ($("seed").value = Math.floor(Math.random() * 100000)));

// ---------------------------------------------------------------- 1. generate one class
$("gen-form").addEventListener("submit", async (e) => {
  e.preventDefault();   // stop the browser from reloading the page
  const body = {
    class_id: Number($("class-select").value),
    num_images: Number($("num-images").value),
    seed: readOptionalInt($("seed")),
    truncation: Number($("truncation").value),
  };

  // client-side validation (the server validates again)
  const problem =
    checkInt("Number of images", body.num_images, 1, 64) ||
    (body.seed !== null ? checkInt("Seed", body.seed, 0, MAX_SEED) : "");
  if (problem) return showError($("gen-error"), problem);

  await withLoading($("gen-loading"), $("gen-error"), $("gen-btn"), async () => {
    const data = await postJSON("/api/generate", body);
    $("all-output").innerHTML = "";
    $("gen-output").innerHTML = "";
    for (const src of data.images) {
      const img = document.createElement("img");
      img.src = src;                      // base64 PNG "data:image/png;base64,..."
      img.alt = data.class_name;
      $("gen-output").appendChild(img);
    }
    $("gen-info").textContent =
      `${data.images.length} x "${data.class_name}" | seed ${data.seed_used} | ` +
      `truncation ${data.truncation} | ${data.time_ms} ms`;
    $("seed").value = data.seed_used;     // so the user can reproduce / tweak it
  });
});

// ---------------------------------------------------------------- 1b. generate all classes
$("gen-all-btn").addEventListener("click", async () => {
  const seed = readOptionalInt($("seed"));
  if (seed !== null) {
    const problem = checkInt("Seed", seed, 0, MAX_SEED);
    if (problem) return showError($("gen-error"), problem);
  }
  const body = { seed: seed, per_class: 10, truncation: Number($("truncation").value) };

  await withLoading($("gen-loading"), $("gen-error"), $("gen-all-btn"), async () => {
    const data = await postJSON("/api/generate_all", body);
    $("gen-output").innerHTML = "";
    // class names on the left, one big grid image on the right (one row per class)
    const labels = data.class_names.map((n) => `<span>${n}</span>`).join("");
    $("all-output").innerHTML =
      `<div class="all-grid"><div class="labels">${labels}</div><img src="${data.grid}" alt="all classes"></div>`;
    $("gen-info").textContent = `All 10 classes x ${data.per_class} | seed ${data.seed_used} | ${data.time_ms} ms`;
  });
});

// ---------------------------------------------------------------- 2. interpolation
$("interp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = {
    class_id: Number($("interp-class").value),
    seed_a: readOptionalInt($("seed-a")),
    seed_b: readOptionalInt($("seed-b")),
    steps: Number($("steps").value),
  };
  const problem =
    (body.seed_a === null ? "Seed A is required." : checkInt("Seed A", body.seed_a, 0, MAX_SEED)) ||
    (body.seed_b === null ? "Seed B is required." : checkInt("Seed B", body.seed_b, 0, MAX_SEED)) ||
    checkInt("Steps", body.steps, 2, 16);
  if (problem) return showError($("interp-error"), problem);

  const btn = e.target.querySelector("button");
  await withLoading($("interp-loading"), $("interp-error"), btn, async () => {
    const data = await postJSON("/api/interpolate", body);
    $("interp-output").innerHTML = data.images
      .map((src, i) => `<img src="${src}" alt="step ${i + 1}" title="step ${i + 1}">`)
      .join("");
  });
});

// ---------------------------------------------------------------- 3. download zip
$("dl-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const classId = $("dl-class").value;            // "" means all classes
  const num = readOptionalInt($("dl-num"));
  const seed = readOptionalInt($("dl-seed"));

  const problem =
    (num === null ? "Number of images is required." : checkInt("Number of images", num, 1, 500)) ||
    (seed !== null ? checkInt("Seed", seed, 0, MAX_SEED) : "");
  if (problem) return showError($("dl-error"), problem);

  // build the query string: /api/download?class_id=7&num_images=100&seed=42
  const params = new URLSearchParams({ num_images: num });
  if (classId !== "") params.set("class_id", classId);
  if (seed !== null) params.set("seed", seed);

  const btn = e.target.querySelector("button");
  await withLoading($("dl-loading"), $("dl-error"), btn, async () => {
    const res = await fetch("/api/download?" + params.toString());
    if (!res.ok) await handleResponse(res);       // throws with the server's error message
    // turn the response into a file and "click" a hidden link to save it
    const blob = await res.blob();
    const match = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = match ? match[1] : "synthetic_dataset.zip";
    a.click();
    URL.revokeObjectURL(a.href);
  });
});

// ---------------------------------------------------------------- 4. metrics
const fmt = (v, digits = 3) => (typeof v === "number" ? v.toFixed(digits) : "-");
const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(2) + "%" : "-");

async function loadMetrics() {
  const out = $("metrics-output");
  const loading = $("metrics-loading");
  show(loading);
  try {
    const data = await getJSON("/api/metrics");
    if (!data.available) {
      out.innerHTML = `<p class="muted">${data.message}</p>`;
      return;
    }
    let html = "";

    // --- image quality / diversity: metrics.json = { model_name: {fid, precision, ...}, ... }
    if (data.metrics) {
      html += "<h3>Image quality &amp; diversity</h3><div class='table-wrap'><table><tr>" +
        "<th>Model</th><th>FID &darr;</th><th>Precision &uarr;</th><th>Recall &uarr;</th>" +
        "<th>Classifier score &uarr;</th><th>Class accuracy &uarr;</th><th>Diversity ratio</th></tr>";
      for (const [name, m] of Object.entries(data.metrics)) {
        if (!m || typeof m !== "object") continue;
        html += `<tr><td>${name}</td><td>${fmt(m.fid, 2)}</td><td>${fmt(m.precision)}</td>` +
          `<td>${fmt(m.recall)}</td><td>${fmt(m.classifier_score, 2)}</td>` +
          `<td>${pct(m.class_accuracy)}</td><td>${fmt(m.diversity_ratio)}</td></tr>`;
      }
      html += "</table></div>";
    } else {
      html += "<p class='muted'>Image quality metrics (metrics.json) not available yet.</p>";
    }

    // --- usefulness: downstream.json = { experiments: [{setting, real_per_class, synthetic, acc_mean, acc_std}] }
    if (data.downstream && Array.isArray(data.downstream.experiments)) {
      html += "<h3>Downstream usefulness (test accuracy of a classifier)</h3><div class='table-wrap'><table><tr>" +
        "<th>Training setting</th><th>Real images / class</th><th>Synthetic from</th><th>Accuracy (mean &plusmn; std)</th></tr>";
      for (const r of data.downstream.experiments) {
        html += `<tr><td>${r.setting}</td><td>${r.real_per_class}</td><td>${r.synthetic || "-"}</td>` +
          `<td>${pct(r.acc_mean)} &plusmn; ${pct(r.acc_std)}</td></tr>`;
      }
      html += "</table></div>";
    } else {
      html += "<p class='muted'>Downstream results (downstream.json) not available yet.</p>";
    }
    out.innerHTML = html;
  } catch (err) {
    out.innerHTML = `<div class="error">Could not load metrics: ${err.message}</div>`;
  } finally {
    hide(loading);
  }
}
$("metrics-btn").addEventListener("click", loadMetrics);

init();
