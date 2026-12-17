/* AutoValue front-end: builds the form from model metadata and drives appraisals. */
(() => {
  "use strict";

  const metadata = JSON.parse(document.getElementById("metadata").textContent);
  const metrics = JSON.parse(document.getElementById("metrics").textContent);
  const GROUP_ORDER = ["Identity", "Engine", "Body", "Dimensions", "Efficiency", "Insurance"];

  const form = document.getElementById("appraisal-form");
  const groupsEl = document.getElementById("form-groups");
  const appraiseBtn = document.getElementById("appraise-btn");
  const priceEl = document.getElementById("price-value");
  const rangeEl = document.getElementById("range-text");
  const gaugeRange = document.getElementById("gauge-range");
  const gaugeMarker = document.getElementById("gauge-marker");
  const gaugeMinEl = document.getElementById("gauge-min");
  const gaugeMaxEl = document.getElementById("gauge-max");
  const confidenceFill = document.getElementById("confidence-fill");
  const confidenceValue = document.getElementById("confidence-value");

  const bestModel = metrics.best_model;
  const bestR2 = metrics.cv_results[bestModel].r2_mean;
  const target = metrics.target_stats;
  const domain = (() => {
    const pad = (target.max - target.min) * 0.08;
    return { min: Math.max(0, target.min - pad), max: target.max + pad };
  })();

  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const pct = (v) => clamp(((v - domain.min) / (domain.max - domain.min)) * 100, 0, 100);

  /* ---------- Build form ---------- */
  function orderedGroups() {
    const groups = {};
    for (const [name, meta] of Object.entries(metadata)) {
      (groups[meta.group] = groups[meta.group] || []).push([name, meta]);
    }
    const names = Object.keys(groups).sort(
      (a, b) => (GROUP_ORDER.indexOf(a) + 99) - (GROUP_ORDER.indexOf(b) + 99)
    );
    return names.map((n) => [n, groups[n]]);
  }

  function buildField(name, meta) {
    const field = document.createElement("div");
    field.className = "field";

    const label = document.createElement("label");
    label.htmlFor = `f-${name}`;
    const labelText = document.createElement("span");
    labelText.textContent = meta.label;
    label.appendChild(labelText);
    if (meta.type === "numeric" && meta.min != null) {
      const hint = document.createElement("span");
      hint.className = "hint";
      hint.textContent = `${fmt(meta.min)}–${fmt(meta.max)}`;
      label.appendChild(hint);
    }
    field.appendChild(label);

    const control = document.createElement("div");
    control.className = "control";

    if (meta.type === "numeric") {
      const input = document.createElement("input");
      input.type = "number";
      input.id = `f-${name}`;
      input.name = name;
      input.value = meta.default;
      if (meta.min != null) input.min = meta.min;
      if (meta.max != null) input.max = meta.max;
      input.step = "any";
      control.appendChild(input);
      if (meta.unit) {
        const unit = document.createElement("span");
        unit.className = "unit";
        unit.textContent = meta.unit;
        control.appendChild(unit);
      }
    } else {
      const select = document.createElement("select");
      select.id = `f-${name}`;
      select.name = name;
      for (const opt of meta.options) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = opt;
        if (opt === meta.default) o.selected = true;
        select.appendChild(o);
      }
      control.appendChild(select);
      const caret = document.createElement("span");
      caret.className = "caret";
      control.appendChild(caret);
    }

    field.appendChild(control);
    return field;
  }

  for (const [groupName, fields] of orderedGroups()) {
    const group = document.createElement("div");
    group.className = "group";

    const head = document.createElement("div");
    head.className = "group-head";
    const headLabel = document.createElement("span");
    headLabel.textContent = groupName;
    head.appendChild(headLabel);
    group.appendChild(head);

    const grid = document.createElement("div");
    grid.className = "group-grid";
    for (const [name, meta] of fields) grid.appendChild(buildField(name, meta));
    group.appendChild(grid);

    groupsEl.appendChild(group);
  }

  /* ---------- Model comparison ---------- */
  (function buildCompare() {
    const rows = document.getElementById("compare-rows");
    const entries = Object.entries(metrics.cv_results).sort(
      (a, b) => b[1].r2_mean - a[1].r2_mean
    );
    for (const [name, m] of entries) {
      const row = document.createElement("div");
      row.className = "compare-row" + (name === bestModel ? " is-best" : "");
      row.innerHTML = `
        <span class="name">${name}</span>
        <span class="track"><span class="fill"></span></span>
        <span class="val">${m.r2_mean.toFixed(3)}</span>`;
      rows.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".fill").style.width = `${clamp(m.r2_mean, 0, 1) * 100}%`;
      });
    }
  })();

  /* ---------- Gauge + confidence setup ---------- */
  gaugeMinEl.textContent = `$${fmt(domain.min)}`;
  gaugeMaxEl.textContent = `$${fmt(domain.max)}`;
  confidenceFill.style.width = `${clamp(bestR2, 0, 1) * 100}%`;
  confidenceValue.textContent = `${bestR2.toFixed(3)} R²`;

  /* ---------- Appraisal ---------- */
  let animation = null;

  function animatePrice(to) {
    const from = Number(priceEl.dataset.value || 0);
    priceEl.dataset.value = to;
    priceEl.classList.remove("is-empty");
    const start = performance.now();
    const dur = 850;
    if (animation) cancelAnimationFrame(animation);
    const step = (now) => {
      const t = Math.min((now - start) / dur, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      priceEl.textContent = fmt(from + (to - from) * eased);
      if (t < 1) animation = requestAnimationFrame(step);
    };
    animation = requestAnimationFrame(step);
  }

  function renderResult(data) {
    animatePrice(data.prediction);
    rangeEl.innerHTML = `Typical range <b>$${fmt(data.low)}</b> – <b>$${fmt(data.high)}</b>`;

    const left = pct(data.low);
    const right = pct(data.high);
    gaugeRange.style.left = `${left}%`;
    gaugeRange.style.width = `${Math.max(right - left, 1)}%`;
    gaugeMarker.style.left = `${pct(data.prediction)}%`;
    gaugeMarker.classList.add("is-live");
  }

  function collect() {
    const payload = {};
    for (const el of form.querySelectorAll("input, select")) {
      payload[el.name] = el.value;
    }
    return payload;
  }

  async function appraise() {
    appraiseBtn.disabled = true;
    appraiseBtn.classList.add("is-loading");
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collect()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      renderResult(data);
    } catch (err) {
      rangeEl.textContent = `Could not appraise: ${err.message}`;
    } finally {
      appraiseBtn.disabled = false;
      appraiseBtn.classList.remove("is-loading");
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    appraise();
  });

  /* ---------- Sample cars ---------- */
  const samples = [
    {
      make: "honda", body_style: "sedan", drive_wheels: "fwd", fuel_type: "gas",
      aspiration: "std", num_of_doors: "four", engine_type: "ohc",
      num_of_cylinders: "four", fuel_system: "mpfi", engine_location: "front",
      symboling: 1, normalized_losses: 110, wheel_base: 96, length: 171,
      width: 65, height: 53, curb_weight: 2500, engine_size: 120, bore: 3.3,
      stroke: 3.2, compression_ratio: 9, horsepower: 100, peak_rpm: 5000,
      city_mpg: 30, highway_mpg: 37,
    },
    {
      make: "bmw", body_style: "sedan", drive_wheels: "rwd", fuel_type: "gas",
      aspiration: "std", num_of_doors: "four", engine_type: "ohc",
      num_of_cylinders: "six", fuel_system: "mpfi", engine_location: "front",
      symboling: 0, normalized_losses: 150, wheel_base: 103, length: 189,
      width: 68, height: 56, curb_weight: 3600, engine_size: 209, bore: 3.6,
      stroke: 3.4, compression_ratio: 8, horsepower: 190, peak_rpm: 5500,
      city_mpg: 17, highway_mpg: 25,
    },
    {
      make: "mercedes-benz", body_style: "wagon", drive_wheels: "rwd",
      fuel_type: "gas", aspiration: "std", num_of_doors: "four",
      engine_type: "ohc", num_of_cylinders: "six", fuel_system: "mpfi",
      engine_location: "front", symboling: 1, normalized_losses: 160,
      wheel_base: 110, length: 195, width: 70, height: 58, curb_weight: 4100,
      engine_size: 260, bore: 3.6, stroke: 3.6, compression_ratio: 9,
      horsepower: 210, peak_rpm: 5500, city_mpg: 15, highway_mpg: 22,
    },
  ];
  let sampleIndex = 0;

  function applySample(sample) {
    for (const [name, value] of Object.entries(sample)) {
      const el = form.querySelector(`[name="${name}"]`);
      if (!el) continue;
      if (el.tagName === "SELECT") {
        const exists = Array.from(el.options).some((o) => o.value === String(value));
        if (exists) el.value = String(value);
      } else {
        el.value = value;
      }
    }
  }

  document.getElementById("sample-btn").addEventListener("click", () => {
    applySample(samples[sampleIndex % samples.length]);
    sampleIndex += 1;
    appraise();
  });

  form.addEventListener("reset", () => {
    setTimeout(() => {
      priceEl.textContent = "—";
      priceEl.classList.add("is-empty");
      priceEl.dataset.value = 0;
      rangeEl.textContent = "Adjust the specification and run an appraisal.";
      gaugeMarker.classList.remove("is-live");
      gaugeRange.style.width = "0";
    }, 0);
  });

  /* ---------- First appraisal on load ---------- */
  window.addEventListener("load", () => setTimeout(appraise, 350));
})();
