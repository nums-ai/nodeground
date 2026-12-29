"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (character) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        character
      ],
  );
const finite = (value) => typeof value === "number" && Number.isFinite(value);
const number = (value, digits = 1) =>
  finite(value)
    ? value.toLocaleString("en-US", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      })
    : "—";
const pct = (value) => (finite(value) ? `${number(value, 1)}%` : "—");
const seconds = (value) =>
  finite(value) ? `${number(value, value > 0 && value < 1 ? 3 : 1)} s` : "—";
const variantName = (config) =>
  config.family === "supervised"
    ? config.variant === "hp_tuned"
      ? "Tuned"
      : "Default"
    : "";
const modelLabel = (config) =>
  [config.display_name, variantName(config)].filter(Boolean).join(" · ");
const variantBadge = (config) =>
  variantName(config)
    ? `<span class="variant-badge">${esc(variantName(config))}</span>`
    : "";
const searchLabel = (config) =>
  [config.display_name, variantName(config), config.family_label]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
const colors = ["#087665", "#c16b38", "#c88143", "#8064b8"];
const textColors = ["#076657", "#b74620", "#186e31", "#64428f"];
const state = {
  data: null,
  metrics: null,
  ratio: "50-25-25",
  mode: "full",
  task: "all",
  metric: "primary",
  statistic: "elo_rating",
  phase: "workflow",
  tab: "leaderboard",
  search: "",
  compareSearch: "",
  family: "all",
  variant: "all",
  sort: "elo_rating",
  ascending: false,
  selected: new Set(),
  dataset: null,
  detail: null,
};
const cellsCache = new Map();
const metricCellsCache = new Map();
const viewCache = new Map();
const comparisonCache = { views: null, promise: null };
const configurations = new Map();
let toastTimer,
  renderVersion = 0;
const RATIOS = ["10-10-80", "50-25-25"];
const METRICS = {
  primary: {
    label: "Primary (AUROC / Accuracy)",
    eligible_task_types: ["binary", "multiclass"],
    higher_is_better: true,
    bounded: true,
  },
  accuracy: {
    label: "Accuracy",
    eligible_task_types: ["binary", "multiclass"],
    higher_is_better: true,
    bounded: true,
  },
  auroc: {
    label: "AUROC",
    eligible_task_types: ["binary"],
    higher_is_better: true,
    bounded: true,
  },
  macro_f1: {
    label: "Macro F1",
    eligible_task_types: ["multiclass"],
    higher_is_better: true,
    bounded: true,
  },
  class1_precision: {
    label: "Class-1 precision",
    eligible_task_types: ["binary"],
    higher_is_better: true,
    bounded: true,
  },
  cross_entropy: {
    label: "Cross-entropy",
    eligible_task_types: ["multiclass"],
    higher_is_better: false,
    bounded: false,
  },
  binary_cross_entropy: {
    label: "Binary cross-entropy",
    eligible_task_types: ["binary"],
    higher_is_better: false,
    bounded: false,
  },
};
const STATISTICS = {
  mean_score: { label: "Effective mean", higher: null },
  elo_rating: { label: "Elo", higher: true },
  mean_rank: { label: "Average rank", higher: false },
  mean_winrate: { label: "Win rate", higher: true },
  improvability_pct: { label: "Mean improvability", higher: false },
};
function metricDefinition() {
  return METRICS[state.metric] || METRICS.primary;
}
function metricLabel(metric = state.metric) {
  return METRICS[metric]?.label || metric;
}
function budgetLabel(ratio = state.ratio) {
  return ratio === "both" ? "Both (10% + 50%)" : `${ratio.split("-")[0]}%`;
}
function selectedRatios() {
  return state.ratio === "both" ? RATIOS : [state.ratio];
}
function scopeKey() {
  return `${state.mode}:${state.ratio}`;
}
function selectionKey() {
  return `${scopeKey()}:${state.task}:${state.metric}`;
}
function cellKey(row) {
  return `${row.dataset}|${row.config_id}`;
}
function metricForDataset(dataset) {
  return state.metric === "primary"
    ? state.data.datasets.find((d) => d.dataset === dataset)?.primary_metric
    : state.metric;
}
function scoreLabel(dataset) {
  return metricLabel(metricForDataset(dataset));
}
function scoreNumber(value) {
  return number(value, metricDefinition().bounded ? 4 : 3);
}
function replacementUnit() {
  return state.ratio === "both" ? "graph–budget conditions" : "datasets";
}
function toast(message) {
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $("#toast").hidden = true;
  }, 4000);
}
async function fetchJson(url) {
  const response = await fetch(
    url,
    { referrerPolicy: "no-referrer" },
  );
  if (!response.ok)
    throw new Error(
      `Comparison data could not be loaded (${response.status}).`,
    );
  return response.json();
}
function view() {
  const rows = viewCache.get(state.metric)?.views;
  const id = `${selectionKey()}`;
  return rows?.find(
    (item) =>
      item.id === id ||
      (item.mode === state.mode &&
        item.label_ratio === state.ratio &&
        item.task_type === state.task),
  );
}
async function ensureView() {
  const metric = state.metric;
  if (viewCache.has(metric)) return viewCache.get(metric).promise;
  const url = state.metrics?.metric_views_files?.[metric];
  if (!url)
    throw new Error(`No comparison is available for ${metricLabel(metric)}.`);
  const entry = { views: null, promise: null };
  entry.promise = fetchJson(url)
    .then((payload) => {
      if (!Array.isArray(payload.views))
        throw new Error("Metric comparison has an invalid format.");
      entry.views = payload.views;
      return payload.views;
    })
    .catch((error) => {
      viewCache.delete(metric);
      throw error;
    });
  viewCache.set(metric, entry);
  return entry.promise;
}
function comparisonView() {
  return comparisonCache.views?.get(selectionKey());
}
async function ensureComparisonData() {
  if (comparisonCache.promise) return comparisonCache.promise;
  comparisonCache.promise = fetchJson("data/comparisons.json")
    .then((payload) => {
      if (
        payload.schema_version !== "nodeground.comparisons.v1" ||
        !Array.isArray(payload.views) ||
        ["source_revision", "source_fingerprint", "code_fingerprint"].some(
          (key) => payload.metadata?.[key] !== state.data.metadata[key],
        )
      )
        throw new Error("Model comparisons use a different benchmark snapshot.");
      comparisonCache.views = new Map(payload.views.map((item) => [item.id, item]));
    })
    .catch((error) => {
      comparisonCache.promise = null;
      throw error;
    });
  return comparisonCache.promise;
}
function config(id) {
  return configurations.get(id) || { config_id: id, display_name: id };
}
function timeResource(row) {
  return row.resources?.[`${state.phase}_seconds`] || {};
}
function valueFor(row, key) {
  if (key === "time") return timeResource(row).median_dataset_cost;
  if (key === "time_overhead") return timeResource(row).mro_log2;
  return row[key];
}
function visibleRows() {
  return [...(view()?.leaderboard || [])].filter((row) => {
    const item = config(row.config_id);
    return (
      (state.family === "all" || item.family === state.family) &&
      (item.family === "foundation" ||
        state.variant === "all" ||
        item.variant === state.variant) &&
      searchLabel(item).includes(state.search)
    );
  });
}
function sortedRows() {
  return visibleRows().sort((a, b) => {
    const av = valueFor(a, state.sort),
      bv = valueFor(b, state.sort);
    const am = av == null || (typeof av === "number" && !finite(av));
    const bm = bv == null || (typeof bv === "number" && !finite(bv));
    if (am || bm) return am === bm ? 0 : am ? 1 : -1;
    const order = typeof av === "string" ? av.localeCompare(bv) : av - bv;
    return state.ascending ? order : -order;
  });
}
function scopedDatasets() {
  const ids = new Set(view()?.dataset_ids || []);
  return (state.data?.datasets || []).filter((d) => ids.has(d.dataset));
}
function currentCells() {
  const ids = new Set(view()?.dataset_ids || []);
  return selectedRatios().flatMap((ratio) => {
    const key = `${state.mode}:${ratio}`,
      rows = cellsCache.get(key)?.rows || [];
    const values = metricCellsCache.get(key)?.lookup;
    return rows
      .filter((row) => ids.has(row.dataset))
      .map((row) => {
        if (state.metric === "primary") return row;
        const metric = values?.get(cellKey(row))?.metrics?.[state.metric];
        return {
          ...row,
          primary_metric: state.metric,
          effective_score: metric?.effective_score ?? null,
          observed_score: metric?.observed_score ?? null,
          valid_observed_indices: metric?.valid_observed_indices ?? 0,
          performance_imputed_pct:
            metric?.performance_imputed_pct ?? row.performance_imputed_pct,
        };
      });
  });
}
async function ensureCells() {
  const mode = state.mode,
    ratios = selectedRatios(),
    metric = state.metric;
  const jobs = ratios.map(async (ratio) => {
    const key = `${mode}:${ratio}`;
    if (!cellsCache.has(key)) {
      const entry = { rows: null, promise: null };
      entry.promise = fetchJson(state.data.dataset_results_files[key])
        .then((payload) => {
          if (!Array.isArray(payload.dataset_results))
            throw new Error("Dataset results have an invalid format.");
          entry.rows = payload.dataset_results;
          return entry.rows;
        })
        .catch((error) => {
          cellsCache.delete(key);
          throw error;
        });
      cellsCache.set(key, entry);
    }
    await cellsCache.get(key).promise;
    if (metric !== "primary") {
      if (!metricCellsCache.has(key)) {
        const entry = { lookup: null, promise: null };
        entry.promise = fetchJson(state.metrics.metric_results_files[key])
          .then((payload) => {
            if (!Array.isArray(payload.dataset_results))
              throw new Error("Metric observations have an invalid format.");
            entry.lookup = new Map(
              payload.dataset_results.map((row) => [cellKey(row), row]),
            );
            return entry.lookup;
          })
          .catch((error) => {
            metricCellsCache.delete(key);
            throw error;
          });
        metricCellsCache.set(key, entry);
      }
      await metricCellsCache.get(key).promise;
    }
  });
  return Promise.all(jobs);
}
function detailsReady() {
  return selectedRatios().every((ratio) => {
    const key = `${state.mode}:${ratio}`;
    return (
      cellsCache.get(key)?.rows &&
      (state.metric === "primary" || metricCellsCache.get(key)?.lookup)
    );
  });
}
function phaseLabel() {
  return state.phase[0].toUpperCase() + state.phase.slice(1);
}
function rowName(row) {
  const item = config(row.config_id);
  return `<span class="family-dot ${esc(item.family)}" aria-hidden="true"></span>${esc(item.display_name)}${variantBadge(item)}`;
}
function overheadTitle(resource) {
  if (finite(resource.mro_log2))
    return `${number(2 ** resource.mro_log2, 2)}× geometric mean relative cost; ${pct(resource.resource_imputed_pct)} of ${replacementUnit()} contain replacement.`;
  return `Undefined for this cohort. Valid condition overheads: ${resource.overhead_valid_datasets ?? "unknown"}; zero-reference conditions: ${resource.zero_reference_datasets ?? "unknown"}.`;
}
function updateMetricControls() {
  const definition = metricDefinition(),
    eligible = definition.eligible_task_types;
  $$("#task-select option").forEach((option) => {
    option.disabled =
      option.value !== "all" && !eligible.includes(option.value);
  });
  if (state.task !== "all" && !eligible.includes(state.task)) {
    state.task = eligible[0];
    $("#task-select").value = state.task;
  }
  const option = $("#statistic-select option[value='improvability_pct']");
  option.disabled = !definition.bounded;
  if (!definition.bounded && state.statistic === "improvability_pct") {
    state.statistic = "elo_rating";
    $("#statistic-select").value = state.statistic;
  }
  $("#statistic-select option[value='mean_score']").textContent =
    "Mean score";
  $(".statistic-control").hidden = state.tab !== "leaderboard";
}
$("#scope-toggle").addEventListener("click", (event) => {
  const button = event.currentTarget;
  button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true"));
});
function renderScope() {
  updateMetricControls();
  $("#scope-toggle").textContent = [
    state.ratio === "both" ? "Both budgets" : state.ratio.split("-")[0] + "% labels",
    $("#mode-select").selectedOptions[0].textContent,
    statisticLabel(),
  ].join(" · ");
  $("#supervised-setting-control").hidden = state.family === "foundation";
  const current = view();
  const datasets = scopedDatasets();
  if (!datasets.some((d) => d.dataset === state.dataset))
    state.dataset = datasets[0]?.dataset || null;
  $("#dataset-select").innerHTML = datasets
    .map(
      (d) =>
        `<option value="${esc(d.dataset)}"${d.dataset === state.dataset ? " selected" : ""}>${esc(d.dataset)}</option>`,
    )
    .join("");
  $("#score-column-label").textContent =
    `Mean ${state.metric === "primary" ? "score" : metricLabel().toLowerCase()}`;
  $("#download-table").disabled = !current;
}
function renderSelection() {
  $("#selection-tray").hidden = state.selected.size === 0;
  $("#selection-summary").textContent =
    `${state.selected.size} configurations selected · choose up to 4`;
  $("#open-comparison").disabled = state.selected.size < 2;
  $("#compare-count").hidden = state.selected.size === 0;
  $("#compare-count").textContent = state.selected.size;
}
function renderComparePicker() {
  const rows = [...configurations.values()]
    .filter((c) => searchLabel(c).includes(state.compareSearch))
    .sort(
      (a, b) =>
        a.display_name.localeCompare(b.display_name) ||
        a.variant.localeCompare(b.variant),
    );
  $("#compare-picker-note").textContent =
    `${state.selected.size} / 4 selected · choose at least 2`;
  $("#compare-model-picker").innerHTML =
    rows
      .map(
        (c) =>
          `<label class="compare-model-option ${state.selected.has(c.config_id) ? "selected" : ""}"><input type="checkbox" data-select-model="${esc(c.config_id)}" ${state.selected.has(c.config_id) ? "checked" : ""} ${state.selected.size >= 4 && !state.selected.has(c.config_id) ? "disabled" : ""} aria-label="Compare ${esc(modelLabel(c))}"><span class="picker-model-name">${rowName(c)}</span></label>`,
      )
      .join("") || '<p class="muted">No configurations match this search.</p>';
  renderSelection();
}
$$("[data-view]").forEach((button) => {
  button.addEventListener("click", () => {
    $$("[data-view]").forEach((item) => {
      item.setAttribute("aria-pressed", String(item === button));
      document.getElementById(item.dataset.view).hidden = item !== button;
    });
    if (state.data && view()) renderLeaderboard();
    scheduleScrollHints();
  });
});

function renderLeaderboard() {
  const current = view(),
    ranks = new Map(
      [...(current?.leaderboard || [])]
        .sort((a, b) => b.elo_rating - a.elo_rating)
        .map((r, i) => [r.config_id, i + 1]),
    );
  const rows = sortedRows();
  const count = (n, word) => n + " " + word + (n === 1 ? "" : "s");
  $("#result-count").textContent = [
    count(scopedDatasets().length, "dataset"),
    count(new Set(rows.map(r => config(r.config_id).method)).size, "model"),
    count(rows.length, "configuration"),
  ].join(" · ");
  const ratings = (current?.leaderboard || []).map(r => r.elo_rating).filter(finite);
  const low = Math.min(...ratings), range = Math.max(...ratings) - low;
  $("#leaderboard-body").innerHTML =
    rows
      .map((row) => {
        const c = config(row.config_id),
          time = timeResource(row);
        const interval =
          finite(row.elo_ci95_low) && finite(row.elo_ci95_high)
            ? `95% interval: ${number(row.elo_ci95_low, 0)} to ${number(row.elo_ci95_high, 0)}`
            : "Point estimate; no bootstrap interval in this view.";
        return `<tr class="${state.selected.has(row.config_id) ? "selected-row" : ""}"><td><label class="selection-checkbox"><input type="checkbox" data-select-model="${esc(row.config_id)}" ${state.selected.has(row.config_id) ? "checked" : ""} aria-label="Compare ${esc(modelLabel(c))}"></label></td><td>${ranks.get(row.config_id)}</td><td><button class="model-button" data-model="${esc(row.config_id)}">${rowName(row)}</button></td><td class="elo-cell" title="${esc(interval)} Bar shows position within the full Elo range."><span class="elo-range" aria-hidden="true"><i style="width:${range && finite(row.elo_rating) ? 100 * (row.elo_rating - low) / range : 0}%"></i></span>${number(row.elo_rating, 0)}</td><td title="Effective mean with the declared GCN replacement policy; equal weight per dataset and budget.">${scoreNumber(row.mean_score)}</td><td>${number(row.mean_rank, 1)}</td><td>${pct(finite(row.mean_winrate) ? row.mean_winrate * 100 : null)}</td><td title="${esc(overheadTitle(time))}">${number(time.mro_log2, 2)}</td><td title="Median of recorded graph–budget costs; raw seconds describe the recorded hardware.">${seconds(time.median_dataset_cost)}</td><td><span class="replacement-pill ${row.performance_imputed_pct > 0 ? "warn" : ""}">${pct(row.performance_imputed_pct)}</span></td></tr>`;
      })
      .join("") ||
    '<tr><td colspan="10" style="text-align:center;padding:30px">No configurations match these filters.</td></tr>';
  $$("[data-sort]").forEach((button) => {
    const active = button.dataset.sort === state.sort;
    const indicator =
      button.querySelector(".sort-indicator") || button.querySelector("span");
    if (indicator)
      indicator.textContent = active ? (state.ascending ? "↑" : "↓") : "";
    button
      .closest("th")
      .setAttribute(
        "aria-sort",
        active ? (state.ascending ? "ascending" : "descending") : "none",
      );
  });
  renderSelection();
  if (!$("#scores").hidden) renderPerformanceChart(rows);
  if (!$("#frontier").hidden) renderCostChart(rows);
}
function axisTicks(min, max, count = 4) {
  return Array.from(
    { length: count + 1 },
    (_, i) => min + ((max - min) * i) / count,
  );
}
function extent(values, padding = 0.08) {
  let min = Math.min(...values),
    max = Math.max(...values);
  if (min === max) {
    const halfSpan = Math.max(Math.abs(min) * 0.1, 0.01);
    min -= halfSpan;
    max += halfSpan;
  }
  const span = max - min;
  return [min - span * padding, max + span * padding];
}
function scoreExtent(values) {
  const [min, max] = extent(values, 0.1);
  return metricDefinition().bounded
    ? [Math.max(0, min), Math.min(1, max)]
    : [Math.max(0, min), max];
}
function tickDigits(min, max, count = 5) {
  const step = (max - min) / count;
  return step > 0 ? Math.max(1, Math.min(8, Math.ceil(-Math.log10(step)))) : 1;
}
function chartWidth(selector, minimum) {
  return Math.max(minimum, $(selector).clientWidth);
}
function svgFrame(width, height, content, label, domain = {}, interactive = false) {
  const attributes = Object.entries(domain)
    .filter(([, value]) => finite(value))
    .map(([key, value]) => `data-${key}="${value}"`)
    .join(" ");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="${interactive ? "group" : "img"}" aria-label="${esc(label)}" font-family="Roboto, Arial, sans-serif" ${attributes}><rect width="${width}" height="${height}" fill="#fff"/>${content}</svg>`;
}
function statisticValue(row) {
  if (state.statistic === "mean_winrate")
    return finite(row.mean_winrate) ? row.mean_winrate * 100 : null;
  return row[state.statistic];
}
function statisticHigher() {
  return state.statistic === "mean_score"
    ? metricDefinition().higher_is_better
    : STATISTICS[state.statistic].higher;
}
function statisticLabel() {
  return state.statistic === "mean_score"
    ? `Mean ${state.metric === "primary" ? "primary score" : metricLabel().toLowerCase()}`
    : STATISTICS[state.statistic].label;
}
function statisticNumber(value) {
  if (
    state.statistic === "mean_winrate" ||
    state.statistic === "improvability_pct"
  )
    return pct(value);
  if (state.statistic === "mean_score") return scoreNumber(value);
  return number(value, state.statistic === "elo_rating" ? 0 : 2);
}
function statisticInterval(row) {
  const fields = state.statistic === "elo_rating"
    ? ["elo_ci95_low", "elo_ci95_high"]
    : state.statistic === "improvability_pct"
      ? ["improvability_ci95_low_pct", "improvability_ci95_high_pct"]
      : [];
  const [low, high] = fields.map((field) => row[field]);
  return finite(low) && finite(high) ? [low, high] : null;
}
function renderPerformanceChart(rows) {
  const valid = rows
    .filter((row) => finite(statisticValue(row)))
    .sort((a, b) => {
      const order = statisticValue(a) - statisticValue(b);
      return (
        (statisticHigher() ? -order : order) ||
        a.config_id.localeCompare(b.config_id)
      );
    });
  $("#performance-chart-title").textContent =
    `${statisticLabel()} across models`;
  if (!valid.length) {
    $("#performance-chart-legend").innerHTML = "";
    $("#performance-chart-note").textContent = "No configurations match the current filters.";
    $("#performance-chart-method").textContent = "Clear the search or change the model filters to see comparable values.";
    $("#performance-chart").innerHTML =
      '<div class="empty-chart">No comparable values match these filters.</div>';
    return;
  }
  const groups = new Map();
  valid.forEach((row) => {
    const item = config(row.config_id);
    const key = item.family !== "foundation"
      ? `${item.family}/${item.method}` : row.config_id;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  });
  // Keep both settings side by side so each interval remains visible.
  const slots = [...groups.values()];
  const values = valid.flatMap((row) => [statisticValue(row), ...(statisticInterval(row) || [])]),
    [ymin, ymax] =
      state.statistic === "mean_score"
        ? scoreExtent(values)
        : extent(values, 0.1);
  const h = 380,
    left = 65,
    right = 16,
    top = 36,
    bottom = 112;
  const w = Math.max(
    720,
    $("#performance-chart").clientWidth,
    slots.length * 54 + left + right,
  );
  const y = (value) =>
    h - bottom - ((value - ymin) / (ymax - ymin)) * (h - top - bottom);
  const step = (w - left - right) / slots.length;
  let content = axisTicks(ymin, ymax, 5)
    .map(
      (tick) =>
        `<line x1="${left}" x2="${w - right}" y1="${y(tick)}" y2="${y(tick)}" stroke="#e5eaec"/><text x="${left - 10}" y="${y(tick) + 4}" text-anchor="end" font-size="12" fill="#607078">${number(tick, tickDigits(ymin, ymax))}</text>`,
    )
    .join("");
  content += `<text x="${left}" y="17" font-size="12" fill="#607078">${esc(statisticLabel())} ${statisticHigher() ? "↑" : "↓"}</text>`;
  $("#performance-chart-legend").innerHTML = `<span><i class="default-swatch"></i>Default</span><span><i class="tuned-swatch"></i>Tuned</span><span><i class="foundation-swatch"></i>Foundation</span>`;
  content += slots
    .map((slot, index) => {
      const cx = left + step * (index + 0.5);
      const paired = slot.length > 1;
      const ordered = [...slot].sort((a, b) =>
        Number(config(a.config_id).variant === "hp_tuned") - Number(config(b.config_id).variant === "hp_tuned"));
      const barWidth = Math.min(paired ? 16 : 22, step * 0.32);
      const center = i => paired ? cx + (i - 0.5) * (barWidth + 3) : cx;
      let bars = ordered.map((row, i) => {
        const c = config(row.config_id), value = statisticValue(row), cy = y(value);
        const color = c.family === "foundation" ? "#c16b38" : c.variant === "default" ? "#a5cfc7" : "#087665";
        const label = modelLabel(c), interval = statisticInterval(row);
        const ciLabel = interval ? ` · 95% CI: ${statisticNumber(interval[0])}–${statisticNumber(interval[1])}` : "";
        return `<g role="button" tabindex="0" data-model="${esc(row.config_id)}" data-bar-value="${value}" data-bar-slot="${index}" aria-label="Inspect ${esc(label)}: ${esc(statisticLabel())} ${esc(statisticNumber(value) + ciLabel)}"><title>${esc(label)} · ${esc(statisticLabel())}: ${esc(statisticNumber(value) + ciLabel)}</title><rect x="${center(i) - barWidth / 2}" y="${cy}" width="${barWidth}" height="${h - bottom - cy}" rx="3" fill="${color}" stroke="${state.selected.has(row.config_id) ? "#161918" : "none"}" stroke-width="2"/></g>`;
      }).join("");
      bars += ordered.map((row, labelIndex) => {
        const c = config(row.config_id), value = statisticValue(row), interval = statisticInterval(row);
        const cxOffset = center(labelIndex);
        const label = modelLabel(c), color = c.variant === "default" ? "#3f7269" : "#203d39";
        const line = interval ? `<path data-ci-low="${interval[0]}" data-ci-high="${interval[1]}" d="M ${cxOffset} ${y(interval[0])} V ${y(interval[1])} M ${cxOffset - 4} ${y(interval[0])} H ${cxOffset + 4} M ${cxOffset - 4} ${y(interval[1])} H ${cxOffset + 4}" fill="none" stroke="${color}" stroke-width="1.4"/>` : "";
        return `<g data-model="${esc(row.config_id)}"><title>${esc(label)} · ${esc(statisticLabel())}: ${esc(statisticNumber(value))}${interval ? ` · 95% CI: ${esc(statisticNumber(interval[0]))}–${esc(statisticNumber(interval[1]))}` : ""}</title>${line}</g>`;
      }).join("");
      const label = config(slot[0].config_id).display_name;
      return `<g data-bar-group="${index}">${bars}<text transform="translate(${cx},${h - bottom + 18}) rotate(-45)" text-anchor="end" font-size="12" fill="#35474f">${esc(label)}</text></g>`;
    })
    .join("");
  const mixed =
    state.metric === "primary" && view()?.task_type === "all"
      ? " Primary uses AUROC on binary and accuracy on multiclass datasets."
      : "";
  $("#performance-chart-note").textContent =
    `${statisticHigher() ? "Higher" : "Lower"} is better · axis starts at ${number(ymin, tickDigits(ymin, ymax))}`;
  $("#performance-chart-method").textContent =
    `Bars are grouped by model. Hover for exact values. ${valid.some((row) => statisticInterval(row)) ? "Centered lines show recorded 95% confidence intervals." : "This view has point estimates without confidence intervals."} Model filters keep ratings and frontier fixed. Effective scores use the declared replacement policy.${state.ratio === "both" ? " Both weights each budget equally within each dataset." : ""}${mixed}`;
  $("#performance-chart").innerHTML = svgFrame(
    w,
    h,
    content,
    `${statisticLabel()} by model configuration`,
    { "y-min": ymin, "y-max": ymax },
    true,
  );
}
function paretoScore(row) {
  return statisticValue(row);
}
function paretoLabel() {
  const percent = state.statistic === "mean_winrate" || state.statistic === "improvability_pct";
  return statisticLabel() + (percent ? " (%)" : "");
}
function paretoFrontier(rows) {
  const higher = statisticHigher();
  const cohort = rows.filter(
    (row) => finite(paretoScore(row)) && finite(timeResource(row).mro_log2),
  );
  return cohort
    .filter(
      (row) =>
        !cohort.some((other) => {
          const cost = timeResource(row).mro_log2;
          const otherCost = timeResource(other).mro_log2;
          const score = paretoScore(row), otherScore = paretoScore(other);
          return (
            otherCost <= cost &&
            (higher ? otherScore >= score : otherScore <= score) &&
            (otherCost < cost || otherScore !== score)
          );
        }),
    )
    .sort((a, b) => timeResource(a).mro_log2 - timeResource(b).mro_log2);
}
function renderCostChart(rows) {
  hideParetoTooltip();
  const higher = statisticHigher(), direction = higher ? "higher" : "lower";
  $("#pareto-description").textContent =
    `${higher ? "Higher" : "Lower"} ${paretoLabel().toLowerCase()} and lower time overhead are better.`;
  $("#pareto-footnote").textContent =
    `MRO: mean log₂ time overhead against the fixed reference pool. Frontier uses the full cohort.${state.ratio === "both" ? " Both weights the budgets equally, with separate time references." : ""}`;
  // Membership uses the full comparison population, even when rows are hidden.
  const frontier = paretoFrontier(view()?.leaderboard || []);
  const frontierIds = new Set(frontier.map((row) => row.config_id));
  const valid = rows.filter(
    (row) => finite(paretoScore(row)) && finite(timeResource(row).mro_log2),
  );
  if (!valid.length) {
    $("#cost-chart").innerHTML =
      '<div class="empty-chart">No comparable performance and time measurements for this view.</div>';
    return;
  }
  const w = chartWidth("#cost-chart", 640),
    h = 410,
    left = 72,
    right = 30,
    top = 36,
    bottom = 60;
  const [xmin, xmax] = extent(valid.map((row) => timeResource(row).mro_log2));
  const values = valid.map(paretoScore);
  const [ymin, ymax] = state.statistic === "mean_score"
    ? scoreExtent(values)
    : extent(values, 0.16);
  const x = (value) =>
    left + ((value - xmin) / (xmax - xmin)) * (w - left - right);
  const y = (value) =>
    h - bottom - ((value - ymin) / (ymax - ymin)) * (h - top - bottom);
  let svg = axisTicks(ymin, ymax)
    .map(
      (tick) =>
        `<line x1="${left}" x2="${w - right}" y1="${y(tick)}" y2="${y(tick)}" stroke="#e5eaec"/><text x="${left - 9}" y="${y(tick) + 3}" text-anchor="end" font-size="12" fill="#607078">${number(tick, tickDigits(ymin, ymax))}</text>`,
    )
    .join("");
  svg += axisTicks(xmin, xmax)
    .map(
      (tick) =>
        `<line x1="${x(tick)}" x2="${x(tick)}" y1="${top}" y2="${h - bottom}" stroke="#f2f5f5"/><text x="${x(tick)}" y="${h - bottom + 19}" text-anchor="middle" font-size="12" fill="#607078">${number(tick, tickDigits(xmin, xmax))}</text>`,
    )
    .join("");
  svg += `<text x="${left}" y="13" font-size="12" fill="#607078">${esc(paretoLabel())} · ${direction} is better ${higher ? "↑" : "↓"}</text><text x="${(w + left - right) / 2}" y="${h - 8}" text-anchor="middle" font-size="12" fill="#607078">${phaseLabel()} time MRO (log₂) · lower is better ←</text>`;
  const stepPath =
    frontier
      .map((row, index) => {
        const cx = x(timeResource(row).mro_log2),
          cy = y(paretoScore(row));
        return index ? `H ${cx} V ${cy}` : `M ${cx} ${higher ? h - bottom : top} V ${cy}`;
      })
      .join(" ") +
    ` H ${Math.max(w - right, x(timeResource(frontier[frontier.length - 1]).mro_log2))}`;
  svg += `<defs><clipPath id="pareto-plot-area"><rect x="${left}" y="${top}" width="${w - left - right}" height="${h - top - bottom}"/></clipPath></defs><path data-frontier-line="true" d="${stepPath}" clip-path="url(#pareto-plot-area)" fill="none" stroke="#5b6656" stroke-width="1.5" stroke-dasharray="6 5"/>`;
  const labelBoxes = [];
  svg += valid
    .sort(
      (a, b) =>
        Number(frontierIds.has(a.config_id)) -
        Number(frontierIds.has(b.config_id)),
    )
    .map((row) => {
      const item = config(row.config_id),
        selected = state.selected.has(row.config_id),
        efficient = frontierIds.has(row.config_id),
        cx = x(timeResource(row).mro_log2),
        cy = y(paretoScore(row)),
        color = efficient
          ? item.family === "foundation"
            ? "#c16b38"
            : "#087665"
          : "#adb5a7",
        r = efficient ? 6.5 : 4;
      const quality = paretoScore(row), time = timeResource(row).mro_log2;
      const label = `${modelLabel(item)}: ${efficient ? "Pareto frontier" : "Dominated"}, ${paretoLabel().toLowerCase()} ${number(quality, 4)}, ${phaseLabel()} time MRO ${number(time, 4)}`;
      // Match filled areas: a diamond's half-diagonal is sqrt(pi/2) * r.
      const diamondRadius = r * Math.sqrt(Math.PI / 2);
      let marker;
      if (item.variant === "hp_tuned")
        marker = `<circle data-marker="circle-plus" cx="${cx}" cy="${cy}" r="${r}" fill="${color}" stroke="white" stroke-width="1"/><path d="M ${cx - r * 0.65} ${cy} H ${cx + r * 0.65} M ${cx} ${cy - r * 0.65} V ${cy + r * 0.65}" fill="none" stroke="white" stroke-width="${efficient ? 1.8 : 1}"/>`;
      else if (item.family === "foundation")
        marker = `<path data-marker="diamond" data-half-diagonal="${diamondRadius}" d="M ${cx} ${cy - diamondRadius} L ${cx + diamondRadius} ${cy} L ${cx} ${cy + diamondRadius} L ${cx - diamondRadius} ${cy} Z" fill="${color}" stroke="white" stroke-width="1"/>`;
      else
        marker = `<circle data-marker="circle" cx="${cx}" cy="${cy}" r="${r}" fill="${color}" stroke="white" stroke-width="1"/>`;
      let annotation = "";
      if (efficient || selected) {
        const text = `${item.display_name}${item.variant === "hp_tuned" ? " · tuned" : item.variant === "default" ? " · default" : ""}`;
        const width = text.length * 6.6,
          alignLeft = cx > w * 0.62;
        let lx = Math.max(
          left + 2,
          Math.min(
            w - right - width - 2,
            alignLeft ? cx - width - 11 : cx + 11,
          ),
        );
        const baseY = Math.max(top + 16, Math.min(h - bottom - 5, cy - 12));
        let ly = baseY;
        for (let tries = 0; tries < 32; tries++) {
          const offset = tries
            ? Math.ceil(tries / 2) * 19 * (tries % 2 ? 1 : -1)
            : 0;
          ly = Math.max(top + 16, Math.min(h - bottom - 5, baseY + offset));
          const box = {
            left: lx,
            right: lx + width,
            top: ly - 14,
            bottom: ly + 3,
          };
          if (
            !labelBoxes.some(
              (other) =>
                box.left < other.right + 3 &&
                box.right > other.left - 3 &&
                box.top < other.bottom + 3 &&
                box.bottom > other.top - 3,
            )
          ) {
            labelBoxes.push(box);
            break;
          }
        }
        annotation = `<line x1="${cx}" y1="${cy}" x2="${alignLeft ? lx + width : lx}" y2="${ly - 4}" stroke="${color}" stroke-opacity=".45" stroke-width=".7"/><rect x="${lx - 3}" y="${ly - 14}" width="${width + 6}" height="18" rx="3" fill="white" fill-opacity=".94"/><text data-model-label="${esc(row.config_id)}" x="${lx}" y="${ly}" font-size="12" fill="${efficient ? item.family === "foundation" ? "#b74620" : "#076657" : "#35474f"}">${esc(text)}</text>`;
      }
      return `<g tabindex="0" role="button" data-model="${esc(row.config_id)}" data-frontier="${efficient}" data-selected="${selected}" data-marker-radius="${r}" data-tooltip-name="${esc(modelLabel(item))}" data-quality="${quality}" data-time="${time}" aria-label="${esc(label)}"><title>${esc(label)}</title><circle cx="${cx}" cy="${cy}" r="${Math.max(10, diamondRadius)}" fill="transparent"/>${selected ? `<circle cx="${cx}" cy="${cy}" r="${diamondRadius + 4}" fill="none" stroke="#161918" stroke-opacity=".55" stroke-width="1"/>` : ""}${marker}${annotation}</g>`;
    })
    .join("");
  $("#cost-chart").innerHTML = svgFrame(
    w,
    h,
    svg,
    `Time and quality Pareto frontier: ${direction} ${paretoLabel().toLowerCase()} and lower time overhead are better`,
    { "x-min": xmin, "x-max": xmax, "y-min": ymin, "y-max": ymax },
    true,
  );
}
function paretoTooltipContent(point) {
  return `<strong>${esc(point.dataset.tooltipName)}</strong><dl><dt>${esc(paretoLabel())}</dt><dd>${number(Number(point.dataset.quality), 4)}</dd><dt>${esc(phaseLabel())} time MRO (log₂)</dt><dd>${number(Number(point.dataset.time), 4)}</dd></dl><span>${point.dataset.frontier === "true" ? "Pareto frontier" : "Outside the frontier"}</span>`;
}
let paretoScrollTimer;
function hideParetoTooltip() {
  clearTimeout(paretoScrollTimer);
  const tooltip = $("#pareto-tooltip");
  if (tooltip) tooltip.hidden = true;
}
function showParetoTooltip(point, event) {
  let tooltip = $("#pareto-tooltip");
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.id = "pareto-tooltip";
    tooltip.className = "pareto-tooltip";
    tooltip.setAttribute("role", "tooltip");
    document.body.append(tooltip);
  }
  tooltip.innerHTML = paretoTooltipContent(point);
  tooltip.hidden = false;
  point.setAttribute("aria-describedby", "pareto-tooltip");
  const bounds = point.getBoundingClientRect();
  const px = event.type.startsWith("pointer") ? event.clientX : bounds.left + bounds.width / 2;
  const py = event.type.startsWith("pointer") ? event.clientY : bounds.top;
  tooltip.style.left = `${Math.max(8, Math.min(window.innerWidth - tooltip.offsetWidth - 8, px + 14))}px`;
  tooltip.style.top = `${Math.max(8, Math.min(window.innerHeight - tooltip.offsetHeight - 8, py + 14))}px`;
}
const paretoHost = $("#cost-chart");
paretoHost.addEventListener("pointerover", (event) => {
  const point = event.target.closest("[data-tooltip-name]");
  if (point) showParetoTooltip(point, event);
});
paretoHost.addEventListener("pointermove", (event) => {
  const point = event.target.closest("[data-tooltip-name]");
  if (point) showParetoTooltip(point, event);
});
paretoHost.addEventListener("pointerout", (event) => {
  const point = event.target.closest("[data-tooltip-name]");
  if (point && !point.contains(event.relatedTarget) && document.activeElement !== point) hideParetoTooltip();
});
paretoHost.addEventListener("focusin", (event) => {
  const point = event.target.closest("[data-tooltip-name]");
  if (point) showParetoTooltip(point, event);
});
paretoHost.addEventListener("focusout", hideParetoTooltip);
window.addEventListener("scroll", () => {
  hideParetoTooltip();
  const point = document.activeElement;
  if (!point?.matches("#cost-chart [data-tooltip-name]")) return;
  // Keyboard focus can scroll a marker into view after its focus event.
  paretoScrollTimer = setTimeout(() => {
    if (document.activeElement !== point) return;
    const bounds = point.getBoundingClientRect(), host = paretoHost.getBoundingClientRect();
    if (bounds.right > Math.max(0, host.left) && bounds.left < Math.min(window.innerWidth, host.right)
      && bounds.bottom > Math.max(0, host.top) && bounds.top < Math.min(window.innerHeight, host.bottom))
      showParetoTooltip(point, { type: "focusin" });
  }, 120);
}, true);
window.addEventListener("resize", hideParetoTooltip);
function renderGraphMap() {
  const datasets = scopedDatasets().filter(
    (item) =>
      finite(item.num_nodes) &&
      item.num_nodes > 0 &&
      finite(item.adjusted_homophily),
  );
  if (!datasets.length) {
    $("#graph-chart").innerHTML =
      '<div class="empty-chart">No complete graph descriptors for this cohort.</div>';
    return;
  }
  const w = chartWidth("#graph-chart", 640),
    h = 410,
    left = 72,
    right = 30,
    top = 36,
    bottom = 60;
  const [xmin, xmax] = extent(
    datasets.map((item) => Math.log10(item.num_nodes)),
    0.12,
  );
  const [ymin, ymax] = extent(
    datasets.map((item) => item.adjusted_homophily),
    0.1,
  );
  const x = (value) =>
    left + ((Math.log10(value) - xmin) / (xmax - xmin)) * (w - left - right);
  const y = (value) =>
    h - bottom - ((value - ymin) / (ymax - ymin)) * (h - top - bottom);
  let svg = axisTicks(ymin, ymax)
    .map(
      (tick) =>
        `<line x1="${left}" x2="${w - right}" y1="${y(tick)}" y2="${y(tick)}" stroke="#e5eaec"/><text x="${left - 10}" y="${y(tick) + 3}" text-anchor="end" font-size="12" fill="#607078">${number(tick, 2)}</text>`,
    )
    .join("");
  svg += axisTicks(xmin, xmax)
    .map(
      (tick) =>
        `<line x1="${x(10 ** tick)}" x2="${x(10 ** tick)}" y1="${top}" y2="${h - bottom}" stroke="#f2f5f5"/><text x="${x(10 ** tick)}" y="${h - bottom + 20}" text-anchor="middle" font-size="12" fill="#607078">${number(10 ** tick, 0)}</text>`,
    )
    .join("");
  svg += `<text x="${left}" y="12" font-size="12" fill="#607078">Adjusted homophily</text><text x="${(w + left - right) / 2}" y="${h - 6}" text-anchor="middle" font-size="12" fill="#607078">Number of nodes · log scale</text>`;
  svg += datasets
    .map((item) => {
      const selected = item.dataset === state.dataset,
        cx = x(item.num_nodes),
        cy = y(item.adjusted_homophily);
      return `<g role="button" tabindex="0" data-dataset="${esc(item.dataset)}" aria-label="Explore ${esc(item.dataset)}: ${number(item.num_nodes, 0)} nodes, adjusted homophily ${number(item.adjusted_homophily, 3)}"><title>${esc(item.dataset)} · ${number(item.num_nodes, 0)} nodes · adjusted homophily ${number(item.adjusted_homophily, 3)}</title><circle cx="${cx}" cy="${cy}" r="${selected ? 8 : 5}" fill="${item.task_type === "binary" ? "#087665" : "#c88143"}" fill-opacity="${selected ? 1 : 0.58}" stroke="${selected ? "#161918" : "white"}" stroke-width="${selected ? 1.5 : 1}"/></g>`;
    })
    .join("");
  const selected = datasets.find((item) => item.dataset === state.dataset);
  if (selected) {
    const cx = x(selected.num_nodes), cy = y(selected.adjusted_homophily);
    const halfWidth = (selected.dataset.length * 6.6 + 12) / 2;
    const labelX = Math.max(left + halfWidth, Math.min(w - right - halfWidth, cx));
    // Draw the selection above all marks without changing keyboard order.
    svg += `<g data-selected-dataset="${esc(selected.dataset)}" aria-hidden="true" pointer-events="none"><circle cx="${cx}" cy="${cy}" r="8" fill="${selected.task_type === "binary" ? "#087665" : "#c88143"}" stroke="#161918" stroke-width="1.5"/><text x="${labelX}" y="${Math.max(top + 12, cy - 18)}" text-anchor="middle" font-size="12" font-weight="500" paint-order="stroke" stroke="white" stroke-width="4" stroke-linejoin="round" fill="#263723">${esc(selected.dataset)}</text></g>`;
  }
  $("#graph-chart").innerHTML = svgFrame(
    w,
    h,
    svg,
    "Graph datasets by number of nodes and adjusted homophily",
    { "x-min": 10 ** xmin, "x-max": 10 ** xmax, "y-min": ymin, "y-max": ymax },
    true,
  );
}
function renderDatasetFacts() {
  const item = state.data.datasets.find(
    (dataset) => dataset.dataset === state.dataset,
  );
  if (!item) {
    $("#dataset-facts").innerHTML =
      '<p class="muted">Choose a dataset to inspect its graph.</p>';
    return;
  }
  const facts = [
    ["Nodes", number(item.num_nodes, 0)],
    ["Edges", number(item.num_edges, 0)],
    ["Features", number(item.num_features, 0)],
    ["Classes", number(item.num_classes, 0)],
    ["Homophily", number(item.edge_homophily, 3)],
    ["Adjusted", number(item.adjusted_homophily, 3)],
  ];
  $("#dataset-facts").innerHTML =
    `<h3>${esc(item.dataset)}</h3><span class="variant-badge">${item.task_type === "binary" ? "Binary" : "Multiclass"} classification</span><div class="facts-grid">${facts.map(([label, value]) => `<div><span>${label}</span><strong>${value}</strong></div>`).join("")}</div><p class="dataset-domain">${esc(item.application_domain || item.source_family || "")}</p>`;
}
function datasetCells(dataset) {
  return currentCells()
    .filter((row) => row.dataset === dataset)
    .sort((a, b) => {
      const av = a.effective_score,
        bv = b.effective_score;
      if (!finite(av) || !finite(bv))
        return finite(av) ? -1 : finite(bv) ? 1 : 0;
      return metricDefinition().higher_is_better ? bv - av : av - bv;
    });
}
function renderDatasetResults() {
  const item = state.data.datasets.find((d) => d.dataset === state.dataset),
    both = state.ratio === "both";
  $("#dataset-title").textContent = item?.dataset || "Choose a dataset";
  $("#dataset-score-note").textContent = item
    ? `${scoreLabel(item.dataset)} · ${budgetLabel()} training labels · ${state.mode === "full" ? "5 split indices" : "1 split index"} per budget · ${phaseLabel()} time. Effective values include declared replacements; observed values remain separate.`
    : "";
  $("#dataset-results-body").closest("table").querySelector("thead").innerHTML =
    `<tr><th>Model</th>${both ? "<th>Labels</th>" : ""}<th>Effective score</th><th>Observed score</th><th>Observed indices</th><th>Replaced</th><th>Time</th></tr>`;
  const rows = datasetCells(state.dataset);
  $("#dataset-results-body").innerHTML = rows
    .map((row) => {
      const c = config(row.config_id),
        time = row.resources?.[`${state.phase}_seconds`] || {};
      return `<tr><td><button class="link-button" data-model="${esc(row.config_id)}">${esc(modelLabel(c))}</button></td>${both ? `<td>${budgetLabel(row.label_ratio)}</td>` : ""}<td><strong>${scoreNumber(row.effective_score)}</strong></td><td>${scoreNumber(row.observed_score)}</td><td>${row.valid_observed_indices ?? "—"} / ${row.required_indices ?? "—"}</td><td>${pct(row.performance_imputed_pct)}</td><td title="${time.imputed_indices ?? 0} replaced indices; ${esc(time.status || "unknown")}">${seconds(time.median_cost)}</td></tr>`;
    })
    .join("");
  const grouped = new Map();
  rows
    .filter((row) => finite(row.effective_score))
    .forEach((row) => {
      if (!grouped.has(row.config_id)) grouped.set(row.config_id, []);
      grouped.get(row.config_id).push(row);
    });
  const best = [...grouped.entries()]
    .sort((a, b) => {
      const av = a[1].reduce((n, r) => n + r.effective_score, 0) / a[1].length,
        bv = b[1].reduce((n, r) => n + r.effective_score, 0) / b[1].length;
      return metricDefinition().higher_is_better ? bv - av : av - bv;
    })
    .slice(0, 12);
  const chartRows = best.flatMap(([, values]) =>
    values.sort((a, b) => a.label_ratio.localeCompare(b.label_ratio)),
  );
  if (!chartRows.length) {
    $("#dataset-chart").innerHTML =
      '<div class="empty-chart">No effective scores for this dataset.</div>';
    return;
  }
  const w = chartWidth("#dataset-chart", 860),
    left = both ? 260 : 220,
    right = 100,
    top = 40,
    bottom = 45,
    rowHeight = 34,
    h = top + chartRows.length * rowHeight + bottom;
  const [xmin, xmax] = scoreExtent(chartRows.map((r) => r.effective_score));
  const x = (value) =>
    left + ((value - xmin) / (xmax - xmin)) * (w - left - right);
  let svg = axisTicks(xmin, xmax, 5)
    .map(
      (t) =>
        `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 10}" y2="${h - bottom}" stroke="#e5eaec"/><text x="${x(t)}" y="${h - bottom + 21}" text-anchor="middle" font-size="12" fill="#607078">${number(t, tickDigits(xmin, xmax))}</text>`,
    )
    .join("");
  svg += chartRows
    .map((row, index) => {
      const c = config(row.config_id),
        cy = top + index * rowHeight,
        barWidth = x(row.effective_score) - left,
        color = c.family === "foundation" ? "#c16b38" : "#087665";
      const name = `${modelLabel(c)}${both ? " · " + budgetLabel(row.label_ratio) : ""}`;
      return `<g role="button" tabindex="0" data-model="${esc(row.config_id)}" aria-label="Inspect ${esc(name)}"><title>${esc(name)}: ${scoreNumber(row.effective_score)}</title><text x="${left - 12}" y="${cy + 14}" text-anchor="end" font-size="12" fill="#56624b">${esc(name)}</text><rect x="${left}" y="${cy}" width="${barWidth}" height="20" rx="3" fill="${color}" fill-opacity="${both && row.label_ratio === "10-10-80" ? 0.55 : 0.8}"/><text x="${left + barWidth + 9}" y="${cy + 14}" font-size="12" fill="#56624b">${scoreNumber(row.effective_score)}</text></g>`;
    })
    .join("");
  svg += `<text x="${left}" y="12" font-size="12" fill="#607078">Top 12 configurations · effective ${esc(scoreLabel(state.dataset))} · axis starts at ${number(xmin, tickDigits(xmin, xmax))}</text>`;
  $("#dataset-chart").innerHTML = svgFrame(
    w,
    h,
    svg,
    `Model ${scoreLabel(state.dataset)} for ${state.dataset}`,
    { "x-min": xmin, "x-max": xmax },
    true,
  );
}
function comparisonConditions() {
  return scopedDatasets().flatMap((d) =>
    selectedRatios().map((ratio) => ({
      dataset: d.dataset,
      label_ratio: ratio,
      metric: metricForDataset(d.dataset),
    })),
  );
}
function winrateColor(value) {
  if (!finite(value)) return "#f0f2ed";
  const low = value <= 50 ? [239, 112, 69] : [242, 243, 238],
    high = value <= 50 ? [242, 243, 238] : [61, 107, 255],
    weight = value <= 50 ? value / 50 : (value - 50) / 50;
  return `rgb(${low.map((channel, i) => Math.round(channel + (high[i] - channel) * weight)).join(",")})`;
}
function renderWinrateMatrix(comparison, selected) {
  const indices = selected.map((id) => comparison.config_ids.indexOf(id)),
    w = Math.min(680, chartWidth("#compare-winrate-chart", Math.max(380, 167 + selected.length * 92))),
    left = 143,
    top = 105,
    side = w - left - 24,
    h = top + side + 70,
    cellSize = side / selected.length;
  let svg = `<text x="${left + side / 2}" y="22" text-anchor="middle" font-size="12" fill="#69716d">COLUMN MODEL</text><text x="18" y="${top + side / 2}" transform="rotate(-90 18 ${top + side / 2})" text-anchor="middle" font-size="12" fill="#69716d">ROW MODEL</text>`;
  selected.forEach((id, i) => {
    const c = config(id),
      name = esc(c.display_name),
      variant = esc(variantName(c)),
      mid = left + (i + 0.5) * cellSize,
      cy = top + (i + 0.5) * cellSize;
    svg += `<text x="${mid}" y="65" text-anchor="middle" font-size="14" font-weight="500" fill="${textColors[i]}">${name}</text><text x="${mid}" y="83" text-anchor="middle" font-size="12" fill="#69716d">${variant}</text><text x="${left - 14}" y="${cy - (variant ? 4 : -4)}" text-anchor="end" font-size="14" font-weight="500" fill="${textColors[i]}">${name}</text>${variant ? `<text x="${left - 14}" y="${cy + 14}" text-anchor="end" font-size="12" fill="#69716d">${variant}</text>` : ""}`;
    selected.forEach((opponent, j) => {
      const value = indices[i] < 0 || indices[j] < 0 ? null : comparison.pairwise_winrate[indices[i]][indices[j]],
        diagonal = i === j,
        x = left + j * cellSize,
        y = top + i * cellSize,
        label = diagonal ? "—" : pct(value);
      svg += `<g data-row-model="${esc(id)}" data-column-model="${esc(opponent)}"><title>${esc(modelLabel(c))} against ${esc(modelLabel(config(opponent)))}: ${diagonal ? "self comparison" : label}</title><rect x="${x + 2}" y="${y + 2}" width="${cellSize - 4}" height="${cellSize - 4}" rx="7" fill="${diagonal ? "#f0f2ed" : winrateColor(value)}"/><text x="${x + cellSize / 2}" y="${y + cellSize / 2 + 6}" text-anchor="middle" font-size="${selected.length === 4 ? 18 : 23}" font-weight="500" fill="#000">${label}</text></g>`;
    });
  });
  const legendX = left + 66,
    legendW = side - 132,
    legendY = top + side + 21;
  svg += `<defs><linearGradient id="winrate-scale"><stop offset="0%" stop-color="${winrateColor(0)}"/><stop offset="50%" stop-color="${winrateColor(50)}"/><stop offset="100%" stop-color="${winrateColor(100)}"/></linearGradient></defs><rect x="${legendX}" y="${legendY}" width="${legendW}" height="9" rx="4" fill="url(#winrate-scale)"/>`;
  [0, 50, 100].forEach((value) => {
    svg += `<text x="${legendX + legendW * value / 100}" y="${legendY + 25}" text-anchor="middle" font-size="12" fill="#69716d">${value}%</text>`;
  });
  $("#compare-winrate-chart").innerHTML = svgFrame(w, h, svg, `Pairwise ${metricLabel()} win rates. Row model beats column model; ties count as half a win.`);
  $("#compare-winrate-note").textContent =
    `${metricLabel()} · ${budgetLabel()} labels · ${comparison.dataset_ids.length} datasets. Wins use ${metricDefinition().higher_is_better ? "higher" : "lower"} test values at each partition index.`;
  $("#compare-winrate-head").innerHTML = `<tr><th scope="col">Row / column</th>${selected.map((id, i) => `<th scope="col" style="color:${textColors[i]}">${esc(modelLabel(config(id)))}</th>`).join("")}</tr>`;
  $("#compare-winrate-body").innerHTML = selected.map((id, i) =>
    `<tr><th scope="row" style="color:${textColors[i]}">${esc(modelLabel(config(id)))}</th>${selected.map((_, j) => `<td>${i === j ? "—" : pct(indices[i] < 0 || indices[j] < 0 ? null : comparison.pairwise_winrate[indices[i]][indices[j]])}</td>`).join("")}</tr>`,
  ).join("");
}
function radarColumns(comparison) {
  const columns = [],
    reversed = new Set(["homophily", "features", "feature_sparsity"]);
  for (let start = 0; start < comparison.subgroups.length;) {
    let end = start + 1;
    while (end < comparison.subgroups.length && comparison.subgroups[end].dimension_key === comparison.subgroups[start].dimension_key) end++;
    const group = comparison.subgroups.slice(start, end);
    columns.push(...(reversed.has(group[0].dimension_key) ? group.reverse() : group));
    start = end;
  }
  return columns;
}
function renderSubgroupRadar(comparison, selected) {
  const columns = radarColumns(comparison),
    indices = selected.map((id) => comparison.config_ids.indexOf(id)),
    values = columns.flatMap((column) => indices.map((i) => column.mean_ranks[i])).filter(finite);
  if (columns.length < 3 || !values.length) {
    $("#compare-subgroup-chart").innerHTML = '<div class="empty-chart">Not enough graph-property groups for this scope.</div>';
    $("#compare-subgroup-head").innerHTML = "";
    $("#compare-subgroup-body").innerHTML = "";
    $("#compare-subgroup-footnote").textContent = "Groups need at least two distinct datasets.";
    $("#compare-subgroup-note").textContent = "";
    return;
  }
  const size = 680,
    cx = 340,
    cy = 332,
    radius = 190,
    rankMax = Math.max(15, Math.ceil(Math.max(...values))),
    angle = (i) => -Math.PI / 2 + i * 2 * Math.PI / columns.length,
    point = (a, r) => [cx + Math.cos(a) * r, cy + Math.sin(a) * r],
    rankRadius = (rank) => (rankMax - rank) / (rankMax - 1) * radius,
    pathPoints = (points) => points.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" "),
    upright = (a) => {
      let degrees = a * 180 / Math.PI + 90;
      while (degrees > 90) degrees -= 180;
      while (degrees < -90) degrees += 180;
      return degrees;
    };
  let svg = "";
  const ticks = [...new Set([1, 5, 10, rankMax > 20 ? 20 : rankMax, rankMax])].filter((rank) => rank <= rankMax);
  ticks.forEach((rank) => {
    const r = rankRadius(rank);
    svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#dfe3dc" stroke-dasharray="2 4"/>`;
    const [x, y] = point(-Math.PI / 4, r);
    svg += `<text x="${x + 5}" y="${y + 3}" font-size="12" fill="#69716d" paint-order="stroke" stroke="#fff" stroke-width="3">${rank}</text>`;
  });
  columns.forEach((column, i) => {
    const a = angle(i),
      [x, y] = point(a, radius),
      [lx, ly] = point(a, radius + 29),
      [nx, ny] = point(a, radius + 46),
      label = column.label === "Intermediate" ? "Medium" : column.label;
    svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#e5e8e1"/><g><title>${esc(column.dimension_label.replace(/\n/g, " "))}: ${esc(label)} · ${column.n_datasets} datasets</title><text x="${lx}" y="${ly}" transform="rotate(${upright(a)} ${lx} ${ly})" text-anchor="middle" dominant-baseline="middle" font-size="14" fill="#3b453d">${esc(label)}</text><text x="${nx}" y="${ny}" transform="rotate(${upright(a)} ${nx} ${ny})" text-anchor="middle" dominant-baseline="middle" font-size="12" fill="#69716d">N=${column.n_datasets}</text></g>`;
  });
  for (let start = 0; start < columns.length;) {
    let end = start + 1;
    while (end < columns.length && columns[end].dimension_key === columns[start].dimension_key) end++;
    const begin = angle(start) - Math.PI / columns.length * 0.68,
      finish = angle(end - 1) + Math.PI / columns.length * 0.68,
      arc = Array.from({length: 30}, (_, i) => point(begin + (finish - begin) * i / 29, radius + 64)),
      mid = (begin + finish) / 2,
      [x, y] = point(mid, radius + 88),
      label = columns[start].dimension_label.replace(/\n/g, " ");
    svg += `<polyline points="${pathPoints(arc)}" fill="none" stroke="#bac2b5"/><text x="${x}" y="${y}" transform="rotate(${upright(mid)} ${x} ${y})" text-anchor="middle" dominant-baseline="middle" font-size="14" font-weight="500" fill="#34412f">${esc(label)}</text>`;
    start = end;
  }
  selected.forEach((id, i) => {
    const ranks = columns.map((column) => column.mean_ranks[indices[i]]),
      points = ranks.map((rank, j) => finite(rank) ? point(angle(j), rankRadius(rank)) : null);
    if (points.every(Boolean)) svg += `<polygon data-subgroup-model="${esc(id)}" points="${pathPoints(points)}" fill="${colors[i]}" fill-opacity="0.045" stroke="${colors[i]}" stroke-width="2.5" stroke-linejoin="round"/>`;
    points.forEach((p, j) => {
      if (!p) return;
      svg += `<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="${colors[i]}" stroke="#fff" stroke-width="1"><title>${esc(modelLabel(config(id)))} · ${esc(columns[j].dimension_label.replace(/\n/g, " "))}: ${esc(columns[j].label)} · mean rank ${number(ranks[j], 2)} · ${columns[j].n_datasets} datasets</title></circle>`;
    });
  });
  $("#compare-subgroup-chart").innerHTML = svgFrame(size, size - 15, svg, `Subgroup mean ranks for ${metricLabel()}. Lower rank is better; farther outward is better. Ranked against ${comparison.config_ids.length} configurations.`, {"rank-min": 1, "rank-max": rankMax});
  $("#compare-subgroup-note").textContent = `Lower rank is better · farther outward is better. Ranks keep the full ${comparison.config_ids.length}-configuration population.`;
  $("#compare-subgroup-footnote").textContent = `For each graph${state.ratio === "both" ? " and budget" : ""}, rank the index-mean ${metricLabel().toLowerCase()}, then average ranks within each subgroup${state.ratio === "both" ? "; the two budgets receive equal weight within each graph" : ""}. This differs from the cards' Average rank, which averages per-index ranks. N counts distinct datasets; groups with fewer than two are omitted. Axis: rank 1–${rankMax}.`;
  $("#compare-subgroup-head").innerHTML = `<tr><th scope="col">Graph property / group</th><th scope="col">N</th>${selected.map((id, i) => `<th scope="col" style="color:${textColors[i]}">${esc(modelLabel(config(id)))}</th>`).join("")}</tr>`;
  $("#compare-subgroup-body").innerHTML = columns.map((column) => `<tr><th scope="row" title="${esc(column.dataset_ids.join(", "))}">${esc(column.dimension_label.replace(/\n/g, " "))} · ${esc(column.label)}</th><td>${column.n_datasets}</td>${indices.map((i) => `<td>${number(column.mean_ranks[i], 2)}</td>`).join("")}</tr>`).join("");
}
function renderComparisonAnalytics(selected) {
  $("#compare-chart-legend").innerHTML = selected.map((id, i) => `<span><i style="background:${colors[i]}" aria-hidden="true"></i>${esc(modelLabel(config(id)))}</span>`).join("");
  const comparison = comparisonView();
  if (!comparison) {
    clearComparisonAnalytics("Loading model comparisons…");
    return;
  }
  renderWinrateMatrix(comparison, selected);
  renderSubgroupRadar(comparison, selected);
}
function renderComparison() {
  renderComparePicker();
  const selected = [...state.selected],
    enough = selected.length >= 2;
  $("#compare-empty").hidden = enough;
  $("#compare-content").hidden = !enough;
  if (!enough) return;
  const lookup = new Map(
    (view()?.leaderboard || []).map((r) => [r.config_id, r]),
  );
  $("#compare-cards").innerHTML = selected
    .map((id, i) => {
      const c = config(id),
        row = lookup.get(id) || {},
        time = timeResource(row);
      return `<article class="card compare-card" style="border-top-color:${colors[i]}"><button class="remove-model" data-remove-model="${esc(id)}" aria-label="Remove ${esc(modelLabel(c))}">×</button><h3>${esc(c.display_name)}</h3>${variantBadge(c)}<dl><div><dt>Mean ${esc(state.metric === "primary" ? "primary score" : metricLabel().toLowerCase())}</dt><dd>${scoreNumber(row.mean_score)}</dd></div><div><dt>Elo</dt><dd>${number(row.elo_rating, 0)}</dd></div><div><dt>Average rank</dt><dd>${number(row.mean_rank, 1)}</dd></div><div><dt>${phaseLabel()} time MRO</dt><dd>${number(time.mro_log2, 2)}</dd></div></dl><p class="chart-footnote">Replaced: ${pct(row.performance_imputed_pct)} score runs · ${pct(time.resource_imputed_pct)} time ${replacementUnit()}</p></article>`;
    })
    .join("");
  renderComparisonAnalytics(selected);
  $("#compare-score-note").textContent =
    `Effective ${metricLabel().toLowerCase()} · ${budgetLabel()} labels. ${metricDefinition().higher_is_better ? "Higher" : "Lower"} is better. Compare models within the same dataset and training budget. Original observed scores remain in each cell's tooltip.`;
  if (!detailsReady()) return;
  const cells = new Map(
    currentCells().map((r) => [
      `${r.dataset}|${r.label_ratio}|${r.config_id}`,
      r,
    ]),
  );
  const conditions = comparisonConditions(),
    both = state.ratio === "both";
  $("#comparison-head").innerHTML =
    `<tr><th>Dataset</th>${both ? "<th>Labels</th>" : ""}<th>Metric</th>${selected.map((id, i) => `<th style="color:${textColors[i]}">${esc(modelLabel(config(id)))}</th>`).join("")}</tr>`;
  $("#comparison-body").innerHTML = conditions
    .map(
      (d) =>
        `<tr><td><button class="link-button" data-dataset="${esc(d.dataset)}">${esc(d.dataset)}</button></td>${both ? `<td>${budgetLabel(d.label_ratio)}</td>` : ""}<td>${esc(metricLabel(d.metric))}</td>${selected
          .map((id) => {
            const cell = cells.get(`${d.dataset}|${d.label_ratio}|${id}`);
            return `<td title="Observed: ${scoreNumber(cell?.observed_score)}; score runs replaced: ${pct(cell?.performance_imputed_pct)}">${scoreNumber(cell?.effective_score)}</td>`;
          })
          .join("")}</tr>`,
    )
    .join("");
  const w = chartWidth("#compare-chart", 860),
    rowHeight = 32,
    left = both ? 270 : 220,
    right = 40,
    top = 60,
    bottom = 32,
    h = top + conditions.length * rowHeight + bottom;
  const values = conditions
    .flatMap((d) =>
      selected.map(
        (id) =>
          cells.get(`${d.dataset}|${d.label_ratio}|${id}`)?.effective_score,
      ),
    )
    .filter(finite);
  if (!values.length) {
    $("#compare-chart").innerHTML =
      '<div class="empty-chart">No finite values for this comparison.</div>';
    return;
  }
  const [xmin, xmax] = scoreExtent(values),
    x = (value) => left + ((value - xmin) / (xmax - xmin)) * (w - left - right);
  let svg = axisTicks(xmin, xmax, 5)
    .map(
      (t) =>
        `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 12}" y2="${h - bottom}" stroke="#e5eaec"/><text x="${x(t)}" y="14" text-anchor="middle" font-size="12" fill="#607078">${number(t, tickDigits(xmin, xmax))}</text>`,
    )
    .join("");
  svg += `<text x="${left}" y="32" font-size="12" fill="#607078">${esc(metricLabel())} · axis starts at ${number(xmin, tickDigits(xmin, xmax))}</text>`;
  svg += conditions
    .map((d, index) => {
      const cy = top + index * rowHeight;
      return `<g><line x1="${left}" x2="${w - right}" y1="${cy}" y2="${cy}" stroke="#f4f5f1"/><text x="${left - 10}" y="${cy + 3}" text-anchor="end" font-size="12" fill="#59664e">${esc(d.dataset)}${both ? " · " + budgetLabel(d.label_ratio) : ""}</text>${selected
        .map((id, i) => {
          const cell = cells.get(`${d.dataset}|${d.label_ratio}|${id}`);
          return finite(cell?.effective_score)
            ? `<circle cx="${x(cell.effective_score)}" cy="${cy + (i - (selected.length - 1) / 2) * 2.3}" r="4" fill="${colors[i]}" fill-opacity=".8"><title>${esc(config(id).display_name)} · ${esc(d.dataset)} · ${budgetLabel(d.label_ratio)}: ${scoreNumber(cell.effective_score)}</title></circle>`
            : "";
        })
        .join("")}</g>`;
    })
    .join("");
  $("#compare-chart").innerHTML = svgFrame(
    w,
    h,
    svg,
    "Selected model scores across dataset and budget conditions",
    { "x-min": xmin, "x-max": xmax },
  );
}
function renderModelDetail() {
  if (!state.detail) return;
  const id = state.detail,
    c = config(id),
    row = view()?.leaderboard.find((r) => r.config_id === id) || {},
    time = timeResource(row),
    both = state.ratio === "both";
  const cells = currentCells().filter((r) => r.config_id === id);
  const interval =
    finite(row.elo_ci95_low) && finite(row.elo_ci95_high)
      ? `95% interval ${number(row.elo_ci95_low, 0)}–${number(row.elo_ci95_high, 0)}`
      : "Point estimate; no bootstrap interval for this view";
  $("#model-detail").hidden = false;
  $("#model-detail").innerHTML =
    `<div class="detail-heading"><div><h3>${esc(c.display_name)} ${variantBadge(c)}</h3><p class="muted">${esc(c.description || c.family_label || "")} · ${esc(metricLabel())} · ${budgetLabel()}</p></div><button class="icon-button" id="close-model-detail" aria-label="Close model detail">×</button></div><div class="detail-stats"><div><span>ELO</span><strong>${number(row.elo_rating, 0)}</strong><small>${esc(interval)}</small></div><div><span>${phaseLabel().toUpperCase()} TIME MRO</span><strong>${number(time.mro_log2, 2)}</strong><small>log₂ overhead · ${pct(time.resource_imputed_pct)} of ${replacementUnit()} replaced</small></div><div><span>SCORE RUNS REPLACED</span><strong>${pct(row.performance_imputed_pct)}</strong><small>${row.failed_runs ?? "—"} recorded failed runs</small></div></div><p class="muted">Observed values remain separate from effective values. Missing observed aggregates indicate incomplete observation coverage. Each budget is shown separately below.</p><div class="table-scroll"><table><caption class="sr-only">${esc(c.display_name)} scores by dataset and budget</caption><thead><tr><th>Dataset</th>${both ? "<th>Labels</th>" : ""}<th>Metric</th><th>Effective score</th><th>Observed score</th><th>Observed indices</th><th>${phaseLabel()} time</th><th>Time replaced</th></tr></thead><tbody>${cells
      .map((cell) => {
        const t = cell.resources?.[`${state.phase}_seconds`] || {};
        return `<tr><td><button class="link-button" data-dataset="${esc(cell.dataset)}">${esc(cell.dataset)}</button></td>${both ? `<td>${budgetLabel(cell.label_ratio)}</td>` : ""}<td>${esc(scoreLabel(cell.dataset))}</td><td>${scoreNumber(cell.effective_score)}</td><td>${scoreNumber(cell.observed_score)}</td><td>${cell.valid_observed_indices ?? "—"} / ${cell.required_indices ?? "—"}</td><td>${seconds(t.median_cost)}</td><td>${t.imputed_indices ?? "—"} / ${cell.required_indices ?? "—"}</td></tr>`;
      })
      .join("")}</tbody></table></div>`;
}
function clearDetailResults(message) {
  const content = `<div class="empty-chart">${esc(message)}</div>`;
  $("#dataset-chart").innerHTML = content;
  $("#compare-chart").innerHTML = content;
  $("#dataset-results-body").innerHTML =
    `<tr><td colspan="7">${esc(message)}</td></tr>`;
  $("#comparison-body").innerHTML = "";
  $("#comparison-head").innerHTML = "";
  if (state.detail)
    $("#model-detail").innerHTML =
      `<div class="detail-heading"><h3>Configuration detail</h3><button class="icon-button" id="close-model-detail" aria-label="Close model detail">×</button></div>${content}`;
}
function clearComparisonAnalytics(message) {
  ["#compare-winrate-chart", "#compare-subgroup-chart"].forEach((host) => {
    $(host).innerHTML = `<div class="empty-chart">${esc(message)}</div>`;
  });
  ["#compare-winrate-head", "#compare-winrate-body", "#compare-subgroup-head", "#compare-subgroup-body"].forEach((host) => {
    $(host).innerHTML = "";
  });
  ["#compare-winrate-note", "#compare-subgroup-note", "#compare-subgroup-footnote"].forEach((host) => {
    $(host).textContent = "";
  });
}
async function renderDetails() {
  if (!state.data || !view()) return;
  const key = selectionKey();
  if (state.tab === "graphs") {
    renderGraphMap();
    renderDatasetFacts();
  }
  const needed =
    state.tab === "graphs" ||
    (state.tab === "compare" && state.selected.size >= 2) ||
    state.detail;
  if (!needed) return;
  if (!detailsReady()) {
    clearDetailResults("Loading dataset-level results…");
    $("#dataset-score-note").textContent =
      `Loading ${metricLabel()} for ${budgetLabel()} training labels…`;
  }
  try {
    await Promise.all([
      ensureCells(),
      ...(state.tab === "compare" ? [ensureComparisonData()] : []),
    ]);
    if (key !== selectionKey()) return;
    if (state.tab === "graphs") renderDatasetResults();
    if (state.tab === "compare") renderComparison();
    if (state.detail) renderModelDetail();
  } catch (error) {
    if (key !== selectionKey()) return;
    clearDetailResults(`${error.message} Refresh to retry.`);
    if (state.tab === "compare") clearComparisonAnalytics(`${error.message} Refresh to retry.`);
    toast(error.message);
  }
}
function clearComparisonView(message) {
  $("#leaderboard-body").innerHTML = "";
  $("#compare-cards").innerHTML = "";
  clearComparisonAnalytics(message);
  $("#download-table").disabled = true;
  ["#performance-chart", "#cost-chart", "#graph-chart"].forEach((host) => {
    $(host).innerHTML = `<div class="empty-chart">${esc(message)}</div>`;
  });
  clearDetailResults(message);
}
async function renderAll() {
  if (!state.data) return;
  updateMetricControls();
  renderComparePicker();
  const version = ++renderVersion;
  if (!view()) clearComparisonView("Loading the selected comparison…");
  try {
    await ensureView();
    if (version !== renderVersion) return;
    if (!view())
      throw new Error(
        "This metric is unavailable for the selected task cohort.",
      );
    $("#load-status").hidden = true;
    renderScope();
    renderLeaderboard();
    if (state.tab === "compare") renderComparison();
    await renderDetails();
  } catch (error) {
    if (version !== renderVersion) return;
    clearComparisonView(`${error.message} Refresh to retry.`);
    toast(error.message);
  }
}
function revealActiveTab() {
  const nav = $(".section-nav"), activeButton = $(`[data-tab="${state.tab}"]`);
  const navBox = nav.getBoundingClientRect(), buttonBox = activeButton.getBoundingClientRect();
  if (buttonBox.left < navBox.left) nav.scrollLeft -= navBox.left - buttonBox.left;
  if (buttonBox.right > navBox.right) nav.scrollLeft += buttonBox.right - navBox.right;
}
function openTab(tab, updateHash = true) {
  if (!["leaderboard", "graphs", "compare", "run"].includes(tab))
    tab = "leaderboard";
  state.tab = tab;
  $$("[data-tab]").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === tab);
    if (button.dataset.tab === tab) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $$(".panel").forEach((panel) => {
    const active = panel.id === `panel-${tab}`;
    panel.hidden = !active;
    panel.classList.toggle("active", active);
  });
  $("#scope-toggle").hidden = tab === "run";
  $(".scope-controls").hidden = tab === "run";
  revealActiveTab();
  if (updateHash) history.replaceState(null, "", `#${tab}`);
  if (state.data) return renderAll();
}
async function toggleModel(id, checked) {
  const focused = document.activeElement;
  const panel = focused?.closest(".panel");
  const focusId = focused?.dataset.selectModel;
  const removedFromCard = focused?.dataset.removeModel;
  if (checked && !state.selected.has(id) && state.selected.size >= 4) {
    toast("Choose up to four configurations for a readable comparison.");
    renderLeaderboard();
    renderComparePicker();
  } else {
    if (checked) state.selected.add(id);
    else state.selected.delete(id);
    await renderAll();
  }
  if (focusId && panel)
    panel.querySelector(`[data-select-model="${CSS.escape(focusId)}"]`)?.focus({ preventScroll: true });
  else if (removedFromCard) $("#compare-search").focus({ preventScroll: true });
}
let detailReturnTarget = null;
async function showModel(id, trigger = document.activeElement) {
  detailReturnTarget = { id, host: trigger?.closest(".chart-host")?.id };
  state.detail = id;
  const rendering = openTab("leaderboard");
  $("#model-detail").hidden = false;
  clearDetailResults("Loading configuration details…");
  await rendering;
  if (state.detail === id) {
    $("#model-detail").scrollIntoView({ behavior: "smooth", block: "start" });
    $("#model-detail").focus({ preventScroll: true });
  }
}
function showDataset(id) {
  state.dataset = id;
  openTab("graphs");
  $("#dataset-select").value = id;
}
function download(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function chartExport(svg, hostId) {
  if (hostId !== "performance-chart") return svg.outerHTML;
  const copy = svg.cloneNode(true), height = Number(copy.getAttribute("height"));
  const width = Number(copy.getAttribute("width"));
  copy.setAttribute("height", height + 64);
  copy.setAttribute("viewBox", `0 0 ${width} ${height + 64}`);
  const legend = [["#a5cfc7", "Default"], ["#087665", "Tuned"], ["#c16b38", "Foundation"]];
  copy.insertAdjacentHTML("beforeend", `<rect x="0" y="${height}" width="${width}" height="64" fill="white"/><text x="24" y="${height + 48}" font-size="12" fill="#35474f">${esc(metricLabel())} · ${budgetLabel()} labels · ${esc(statisticLabel())} · ${statisticHigher() ? "higher" : "lower"} is better</text>` + legend.map(([color, label], i) =>
    `<rect x="${24 + i * 180}" y="${height + 14}" width="12" height="12" rx="2" fill="${color}"/><text x="${44 + i * 180}" y="${height + 24}" font-size="12" fill="#35474f">${label}</text>`).join(""));
  return copy.outerHTML;
}
function downloadTable() {
  if (!view()) return;
  const headers = [
    "config_id",
    "model",
    "variant",
    "mode",
    "label_ratio",
    "task",
    "evaluation_metric",
    "resource_phase",
    "actual_datasets",
    "evaluation_conditions",
    "elo_rating",
    "elo_ci95_low",
    "elo_ci95_high",
    "effective_mean_score",
    "observed_mean_score",
    "valid_observed_runs",
    "mean_rank",
    "mean_winrate",
    "improvability_pct",
    "time_mro_log2",
    "median_condition_time_seconds",
    "performance_replaced_runs_pct",
    "time_replaced_conditions_pct",
  ];
  const csvValue = (value) => `"${String(value ?? "").replace(/"/g, '""')}"`;
  const rows = sortedRows().map((row) => {
    const c = config(row.config_id),
      time = timeResource(row);
    return [
      row.config_id,
      c.display_name,
      c.variant,
      state.mode,
      state.ratio,
      state.task,
      state.metric,
      state.phase,
      view().actual_datasets,
      view().evaluation_conditions,
      row.elo_rating,
      row.elo_ci95_low,
      row.elo_ci95_high,
      row.mean_score,
      row.observed_mean_score,
      row.valid_observed_runs,
      row.mean_rank,
      row.mean_winrate,
      row.improvability_pct,
      time.mro_log2,
      time.median_dataset_cost,
      row.performance_imputed_pct,
      time.resource_imputed_pct,
    ];
  });
  download(
    [headers, ...rows].map((row) => row.map(csvValue).join(",")).join("\n"),
    `nodeground-${state.mode}-${state.ratio}-${state.task}-${state.metric}-${state.phase}.csv`,
    "text/csv;charset=utf-8",
  );
}
document.addEventListener("click", (event) => {
  const button = event.target.closest("button,[data-model],[data-dataset]");
  if (!button) return;
  if (button.dataset.tab) openTab(button.dataset.tab);
  if (button.dataset.ratio) {
    state.ratio = button.dataset.ratio;
    $$("[data-ratio]").forEach((b) => {
      const active = b.dataset.ratio === state.ratio;
      b.classList.toggle("selected", active);
      b.setAttribute("aria-pressed", active);
    });
    renderAll();
  }
  if (button.dataset.phase) {
    state.phase = button.dataset.phase;
    $$("[data-phase]").forEach((b) => {
      const active = b.dataset.phase === state.phase;
      b.classList.toggle("selected", active);
      b.setAttribute("aria-pressed", active);
    });
    renderAll();
  }
  if (button.dataset.sort) {
    state.ascending =
      state.sort === button.dataset.sort
        ? !state.ascending
        : [
            "display_name",
            "mean_rank",
            "time",
            "time_overhead",
            "performance_imputed_pct",
          ].includes(button.dataset.sort) ||
          (button.dataset.sort === "mean_score" &&
            !metricDefinition().higher_is_better);
    state.sort = button.dataset.sort;
    renderLeaderboard();
  }
  if (button.dataset.model) {
    hideParetoTooltip();
    showModel(button.dataset.model, button);
  }
  if (button.dataset.dataset) showDataset(button.dataset.dataset);
  if (button.dataset.removeModel)
    toggleModel(button.dataset.removeModel, false);
  if (button.dataset.downloadChart) {
    const svg = $(`#${button.dataset.downloadChart} svg`);
    if (svg)
      download(
        chartExport(svg, button.dataset.downloadChart),
        `nodeground-${button.dataset.downloadChart}-${state.mode}-${state.ratio}-${state.metric}-${state.statistic}-${state.phase}.svg`,
        "image/svg+xml",
      );
    else toast("No chart is available to download in this view.");
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") hideParetoTooltip();
  const target = event.target.closest('svg [role="button"]');
  if (target && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  }
});
document.addEventListener("change", (event) => {
  const target = event.target;
  if (target.dataset.selectModel)
    toggleModel(target.dataset.selectModel, target.checked);
});
$("#model-search").addEventListener("input", (event) => {
  state.search = event.target.value.trim().toLowerCase();
  renderLeaderboard();
});
$("#family-select").addEventListener("change", (event) => {
  state.family = event.target.value;
  $("#supervised-setting-control").hidden = state.family === "foundation";
  renderLeaderboard();
});
$("#variant-select").addEventListener("change", (event) => {
  state.variant = event.target.value;
  renderLeaderboard();
});
$("#mode-select").addEventListener("change", (event) => {
  state.mode = event.target.value;
  renderAll();
});
$("#task-select").addEventListener("change", (event) => {
  state.task = event.target.value;
  renderAll();
});
$("#metric-select").addEventListener("change", (event) => {
  state.metric = event.target.value;
  if (state.sort === "mean_score")
    state.ascending = !metricDefinition().higher_is_better;
  renderAll();
});
$("#statistic-select").addEventListener("change", (event) => {
  state.statistic = event.target.value;
  renderScope();
  renderLeaderboard();
});
$("#compare-search").addEventListener("input", (event) => {
  state.compareSearch = event.target.value.trim().toLowerCase();
  renderComparePicker();
});
$("#dataset-select").addEventListener("change", (event) => {
  state.dataset = event.target.value;
  renderDetails();
});
$("#clear-comparison").addEventListener("click", () => {
  state.selected.clear();
  renderAll();
});
$("#open-comparison").addEventListener("click", () => openTab("compare"));
function focusComparePicker() {
  $("#compare-search").scrollIntoView({ behavior: "smooth", block: "center" });
  $("#compare-search").focus({ preventScroll: true });
}
$("#compare-add").addEventListener("click", focusComparePicker);
$("#compare-start").addEventListener("click", focusComparePicker);
$("#download-table").addEventListener("click", downloadTable);
$("#open-methodology").addEventListener("click", () => {
  $("#methodology").open = true;
  $("#methodology").scrollIntoView({ behavior: "smooth", block: "start" });
});
document.addEventListener("click", (event) => {
  if (event.target.closest("#close-model-detail")) {
    state.detail = null;
    $("#model-detail").hidden = true;
    const returnSelector = `[data-model="${CSS.escape(detailReturnTarget?.id || "")}"]`;
    const origin = detailReturnTarget?.host ? $(`#${detailReturnTarget.host}`) : $("#leaderboard-body");
    const visibleOrigin = origin?.getClientRects().length ? origin.querySelector(returnSelector) : null;
    (visibleOrigin || $("#leaderboard-body").querySelector(returnSelector) || $("#model-search"))?.focus();
  }
});
window.addEventListener("hashchange", () =>
  openTab(location.hash.slice(1), false),
);

// Keep scrollable figures readable without shrinking their labels on phones.
const scrollRegions = new WeakMap();
let scrollRegionIndex = 0, scrollUpdatePending = false;
const scrollResizeObserver = new ResizeObserver(scheduleScrollHints);
function scheduleScrollHints() {
  if (scrollUpdatePending) return;
  scrollUpdatePending = true;
  requestAnimationFrame(() => {
    scrollUpdatePending = false;
    $$(".chart-host, .table-scroll, pre").forEach((host) => {
      let hint = scrollRegions.get(host);
      if (!hint) {
        hint = document.createElement("p");
        hint.className = "scroll-hint";
        hint.id = `scroll-hint-${++scrollRegionIndex}`;
        hint.hidden = true;
        host.after(hint);
        scrollRegions.set(host, hint);
        scrollResizeObserver.observe(host);
        host.setAttribute("tabindex", "0");
        host.setAttribute("role", "region");
        if (!host.getAttribute("aria-label"))
          host.setAttribute("aria-label", host.querySelector("caption")?.textContent.trim()
            || host.querySelector("svg")?.getAttribute("aria-label")
            || (host.matches("pre") ? "Example command" : "Results chart"));
      }
      const visible = host.getClientRects().length > 0;
      const horizontal = visible && host.scrollWidth > host.clientWidth + 2;
      const vertical = visible && host.scrollHeight > host.clientHeight + 2;
      const text = horizontal && vertical ? "↔ ↕ Scroll to explore all columns and rows"
        : horizontal ? "↔ Scroll horizontally to explore the full view"
        : vertical ? "↕ Scroll to explore more rows" : "";
      hint.hidden = !text;
      if (hint.textContent !== text) hint.textContent = text;
      if (text) host.setAttribute("aria-describedby", hint.id);
      else host.removeAttribute("aria-describedby");
    });
  });
}
new MutationObserver(scheduleScrollHints).observe($("main"), { childList: true, subtree: true });
scheduleScrollHints();
let chartResizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(chartResizeTimer);
  chartResizeTimer = setTimeout(() => {
    revealActiveTab();
    if (!state.data || !view()) return;
    if (state.tab === "leaderboard") renderLeaderboard();
    if (state.tab === "graphs") {
      renderGraphMap();
      if (detailsReady()) renderDatasetResults();
    }
    if (state.tab === "compare") renderComparison();
    scheduleScrollHints();
  }, 160);
});

async function load() {
  try {
    const [data, metrics] = await Promise.all([
      fetchJson("data/leaderboard.json"),
      fetchJson("data/metrics.json"),
    ]);
    if (
      data.schema_version !== "nodeground.leaderboard.v1" ||
      !Array.isArray(data.datasets) ||
      !Array.isArray(data.configurations) ||
      !metrics.metric_views_files ||
      !metrics.metric_results_files ||
      Object.keys(METRICS).some(
        (metric) => !metrics.metric_views_files[metric],
      ) ||
      metrics.metadata?.source_revision !== data.metadata?.source_revision ||
      ["source_fingerprint", "code_fingerprint"].some(
        (key) => metrics.metadata?.[key] !== data.metadata?.[key],
      )
    )
      throw new Error(
        "The comparison data has an unsupported or inconsistent format.",
      );
    state.data = data;
    state.metrics = metrics;
    data.configurations.forEach((item) =>
      configurations.set(item.config_id, item),
    );
    $("#metric-select").innerHTML = Object.entries(METRICS)
      .map(
        ([id, definition]) =>
          `<option value="${id}">${esc(id === "primary" ? "Primary score" : definition.label)}</option>`,
      )
      .join("");
    const m = data.metadata || {};
    $("#source-description").innerHTML =
      `Source: <a href="https://huggingface.co/datasets/nums-ai/nodeground" target="_blank" rel="noopener">${esc(m.source_repo || "nums-ai/nodeground")}</a>, pinned revision <span class="source-sha">${esc(m.source_revision || "unavailable")}</span>.${m.code_fingerprint ? ` Analysis SHA-256: <span class="source-sha">${esc(m.code_fingerprint)}</span>.` : ""}`;
    $("#data-version").textContent =
      `Baseline · ${m.source_revision ? m.source_revision.slice(0, 8) : "pinned revision"}`;
    await openTab(location.hash.slice(1) || "leaderboard", false);
  } catch (error) {
    clearComparisonView(error.message);
    $("#load-status").hidden = false;
    $("#load-status").classList.add("error");
    $("#load-status").textContent =
      `${error.message} Refresh to retry. Results are not shown until the pinned data is available.`;
  }
}
load();
