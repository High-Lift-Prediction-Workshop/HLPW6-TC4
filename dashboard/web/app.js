"use strict";
const $ = (id) => document.getElementById(id);
const colors = ["#1368ce", "#bc4e21", "#167c67", "#7b4faa", "#ac4276", "#637820"];
const state = { config: null, importing: false, rows: [], selected: new Set(), view: "submissions", charts: {}, profileData: [], request: 0 };
const text = (tag, value, className = "") => { const e = document.createElement(tag); e.textContent = value; e.className = className; return e; };
const format = (value, digits = 3) => value === null || value === undefined ? "Not submitted" : Number(value).toFixed(digits);
// Use the evaluator's decimal half-up display value, as used for competition ranks.
const metricValue = (row, key) => key === "overall_score" ? (row.displayed_score ?? row.metric_values[key]) : row.metric_values[key];
const scopeLabel = (scope) => scope === "surface_only" ? "Surface only" : "Surface + volume";
const trainingLabel = (value) => ({from_scratch:"From scratch", pretrained_zero_shot:"Pretrained · zero-shot", pretrained_official_train:"Pretrained · fine-tuned"}[value] || value);
function status(message, error = false, retry = null, label = "Retry") {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
  const button = $("status-retry");
  button.hidden = !retry;
  button.textContent = label;
  button.onclick = retry;
}
async function api(path, options) {
  const response = await fetch(path, options);
  let value;
  try { value = await response.json(); }
  catch { throw new Error(`Unexpected response from the local dashboard (HTTP ${response.status}).`); }
  if (!response.ok) {
    const error = new Error(typeof value?.detail === "string" ? value.detail : `Local request failed (HTTP ${response.status}).`);
    error.httpStatus = response.status;
    throw error;
  }
  return value;
}
function shownRows() {
  const query = $("search").value.toLowerCase();
  return state.rows.filter((row) => (!$("split-filter").value || row.split_id === $("split-filter").value)
    && (!$("scope-filter").value || row.prediction_scope === $("scope-filter").value)
    && (!$("latest-only").checked || row.is_latest)
    && (!query || `${row.method_name} ${row.submission_id}`.toLowerCase().includes(query)))
    .sort((a, b) => a.split_id.localeCompare(b.split_id) || b.metric_values.overall_score - a.metric_values.overall_score);
}
function selectedRows() { return shownRows().filter((row) => state.selected.has(row.import_id)); }
function group(row) { return `${row.split_id}:${row.case_set_sha256}:${row.training_case_set_sha256}:${row.validation_case_set_sha256}:${row.evaluator_version}`; }
function selectionDifferences(rows) {
  const fields = {split_id:"splits", training_case_set_sha256:"training cases", validation_case_set_sha256:"validation cases", case_set_sha256:"test cases", evaluator_version:"evaluator versions"};
  return Object.entries(fields).filter(([key]) => new Set(rows.map((row) => row[key])).size > 1).map(([,label]) => label);
}
function importAvailability(config) {
  if (config.native_import_enabled) {
    const demo = config.allow_demonstration ? " Demo ZIPs are also accepted and remain unranked." : "";
    return {enabled:true, label:"Choose submission ZIP", message:`Drop a ZIP here or choose a file to verify it with the HLPW6 evaluator locally.${demo}`};
  }
  if (config.allow_demonstration) return {enabled:true, label:"Choose demo ZIP", message:"Synthetic demo ZIPs only. Demonstration results are labelled and unranked."};
  return {enabled:false, label:"Imports disabled", message:"Local imports are disabled. You can still browse CFD profiles."};
}
function renderImport() {
  const {enabled, label, message} = importAvailability(state.config);
  $("choose-package").disabled = $("package-file").disabled = !enabled || state.importing;
  $("choose-package").textContent = state.importing ? "Importing…" : label;
  $("import-help").textContent = state.importing ? "Please wait for this import to finish before choosing another ZIP." : message;
  const zone = $("drop-zone");
  zone.classList.toggle("disabled", !enabled);
  zone.classList.toggle("busy", state.importing);
  zone.setAttribute("aria-busy", String(state.importing));
}
function compatibleSelection() {
  const rows = selectedRows();
  return rows.length && new Set(rows.map(group)).size === 1 ? rows : [];
}
function rankRows(rows) {
  const groups = new Map(), ranks = new Map();
  rows.filter((r) => r.evaluation_kind !== "demonstration" && r.compute_summary).forEach((row) => {
    const key = `${group(row)}:${row.prediction_scope}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  });
  for (const list of groups.values()) {
    list.sort((a, b) => b.displayed_score - a.displayed_score);
    let rank = 0, previous;
    list.forEach((row, index) => { if (row.displayed_score !== previous) {rank = index + 1; previous = row.displayed_score;} ranks.set(row.import_id, rank); });
  }
  return ranks;
}
function renderRows() {
  const rows = shownRows(), body = $("submissions-body"), ranks = rankRows(rows);
  body.replaceChildren();
  for (const row of rows) {
    const tr = document.createElement("tr"), selectCell = document.createElement("td"), checkbox = document.createElement("input");
    checkbox.type = "checkbox"; checkbox.checked = state.selected.has(row.import_id); checkbox.setAttribute("aria-label", `Compare ${row.method_name}`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        if (state.selected.size >= 6) { checkbox.checked = false; return status("Compare up to six results at a time.", true); }
        state.selected.add(row.import_id);
      } else state.selected.delete(row.import_id);
      renderSelection();
    });
    selectCell.append(checkbox); tr.append(selectCell, text("td", ranks.get(row.import_id) ?? "—"));
    const method = text("td", "", "method"); method.append(text("strong", row.method_name), text("div", row.submission_id, "secondary-text"));
    if (row.evaluation_kind === "demonstration") method.append(text("span", "Demonstration · unranked", "badge demo"));
    else if (!row.compute_summary) method.append(text("span", "Missing compute · unranked", "badge demo"));
    tr.append(method, text("td", row.split_id));
    const scope = document.createElement("td"); scope.append(text("span", scopeLabel(row.prediction_scope), `badge ${row.prediction_scope === "surface_only" ? "surface" : ""}`)); tr.append(scope);
    for (const key of ["overall_score", "field_score", "force_score", "diagnostic_score"]) tr.append(text("td", format(metricValue(row, key), 1), `number ${key === "overall_score" ? "score" : ""}`));
    tr.append(text("td", trainingLabel(row.training_regime)));
    const actions = text("td", "", "row-actions"), download = text("a", "ZIP"); download.href = `/api/submissions/${row.import_id}/package`;
    const remove = text("button", "Remove", "text-button"); remove.type = "button";
    remove.addEventListener("click", async () => {
      if (!confirm(`Remove ${row.method_name} from this dashboard? Its ZIP will be kept in local trash.`)) return;
      try { await api(`/api/submissions/${row.import_id}`, {method:"DELETE"}); state.selected.delete(row.import_id); await refresh(); status("Result removed. Its ZIP is retained in local trash."); } catch (error) {status(error.message, true);}
    });
    actions.append(download, remove); tr.append(actions); body.append(tr);
  }
  $("empty-state").hidden = rows.length > 0;
  $("empty-state").querySelector("h2").textContent = state.rows.length ? "No results match these filters" : "Browse CFD profiles";
  $("empty-state").querySelector("p").textContent = state.rows.length ? "Change the split, scope or search text to find your imported results." : `Explore ${state.config.ground_truth.case_ids.length.toLocaleString("en-US")} native CFD cases without importing a ZIP.`;
  $("result-count").textContent = rows.length; renderSelection();
}
function renderSelection() {
  $("selected-count").textContent = selectedRows().length;
  if (state.view === "comparison") renderComparison();
  if (state.view === "compute") renderCompute();
  if (state.view === "profiles") { populateCases(); renderProfile(); }
  if (state.view === "regions") renderRegions();
}
function chart(id, type, data, options = {}) {
  if (state.charts[id]) state.charts[id].destroy();
  const container = $(id); container.replaceChildren(); const canvas = document.createElement("canvas"); container.append(canvas);
  state.charts[id] = new Chart(canvas, {type, data, options:{responsive:true, maintainAspectRatio:false, animation:false,
    plugins:{legend:{position:"bottom", labels:{usePointStyle:true, boxWidth:8, padding:17}}, tooltip:{intersect:false}}, ...options}});
}
function clearChart(id) { if (state.charts[id]) {state.charts[id].destroy(); delete state.charts[id];} $(id).replaceChildren(); }
function selectionMessage() {
  const differences = selectionDifferences(selectedRows());
  return differences.length ? `Cannot compare: ${differences.join(", ")} do not match. Select matching results.` : "Select results in the Results tab.";
}
function showView(name) {
  state.view = name; state.request++;
  document.querySelectorAll(".tabs button").forEach((button) => {
    const active = button.dataset.view === name;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  });
  document.querySelectorAll(".view").forEach((view) => view.hidden = view.id !== `view-${name}`);
  renderSelection();
}
function renderMetricDefinitions() {
  const head = document.createElement("thead"), hr = document.createElement("tr"), body = document.createElement("tbody");
  ["Metric", "ID", "Weighting", "Aggregation"].forEach((label) => hr.append(text("th",label))); head.append(hr);
  state.config.metrics.forEach((metric) => {
    const tr = document.createElement("tr");
    [metric.label, metric.id, metric.weighting.replaceAll("_"," "), metric.aggregation.replaceAll("_"," ")].forEach((value) => tr.append(text("td",value)));
    body.append(tr);
  });
  $("metric-definitions").replaceChildren(head,body);
}
const computeNumber = value => value == null ? "—" : value.toLocaleString("en-US", {maximumSignificantDigits: 5});
function computeMethod(row) {
  const cell = text("td", "", "method");
  cell.append(text("strong", row.method_name),
    text("div", row.submission_id, "secondary-text"),
    text("div", `${row.split_id} · ${scopeLabel(row.prediction_scope)} · ${row.test_case_count} cases`, "secondary-text"));
  if (row.evaluation_kind === "demonstration") cell.append(text("span", "Demonstration", "badge demo"));
  return cell;
}
function allocationCell(block, precision = "") {
  const {type, vendor, model} = block.accelerator;
  const cell = text("td", [type.toUpperCase(), vendor || "?", model || "?", precision].join(" "), "method");
  cell.append(text("div", `${block.devices_per_job ?? "?"}/job · ${block.max_concurrent_device_count} max`, "secondary-text"));
  return cell;
}
function computeNotes(title, notes) {
  const cell = text("td", "", "method"), detail = document.createElement("details");
  detail.append(text("summary", title), text("p", notes));
  cell.append(detail);
  return cell;
}
function computeComparable(rows) {
  if (rows.length < 2 || selectionDifferences(rows).length) return false;
  const keys = new Set();
  for (const row of rows) {
    const t = row.compute?.inference_compute;
    if (!t || row.evaluation_kind === "demonstration" || !t.includes_preprocessing || !t.includes_mapping
        || !t.accelerator.vendor || !t.accelerator.model || !t.devices_per_job
        || ["unknown", "other", "mixed"].includes(t.execution.precision)) return false;
    keys.add(JSON.stringify([row.prediction_scope, t.accelerator.type, t.accelerator.vendor,
      t.accelerator.model, t.devices_per_job, t.max_concurrent_device_count, t.execution.precision]));
  }
  return keys.size === 1;
}
function renderCompute() {
  const selected = selectedRows(), rows = selected.length ? selected : shownRows();
  const inference = $("inference-body"), training = $("training-body");
  inference.replaceChildren(); training.replaceChildren(); clearChart("compute-chart");
  const comparable = computeComparable(rows);
  $("compute-message").textContent = !rows.length ? "Import a result or change the filters."
    : comparable ? "Compare throughput and accuracy. Check measurement notes before drawing conclusions."
    : "Select matching results in Results to plot accuracy against throughput. The plot requires the same split, cases, evaluator, scope, hardware, allocation and precision, with preprocessing and mapping included.";
  if (comparable) {
    chart("compute-chart", "scatter", {datasets: rows.map((row, i) => ({
      label: row.method_name, backgroundColor: colors[i % colors.length], pointRadius: 6,
      data: [{x: row.compute_summary.cases_per_second, y: metricValue(row, "overall_score")}]
    }))}, {scales: {x: {beginAtZero:true, title:{display:true, text:"Complete cases / second"}},
      y: {min:0, max:100, title:{display:true, text:"Accuracy score"}}}});
  }
  for (const row of rows) {
    const tr = document.createElement("tr"), c = row.compute_summary;
    tr.append(computeMethod(row));
    inference.append(tr);
    if (!c) {
      const missing = text("td", "Compute not reported · ineligible for submission", "secondary-text");
      missing.colSpan = 9; tr.append(missing); continue;
    }
    const timing = row.compute.inference_compute;
    tr.append(allocationCell(timing, c.inference_precision.toUpperCase()),
      text("td", format(metricValue(row, "overall_score"), 1), "score number"));
    for (const value of [c.cases_per_second, c.seconds_per_case, c.device_seconds_per_case,
      c.inference_wall_seconds, c.inference_device_seconds, c.peak_device_memory_bytes == null ? null : c.peak_device_memory_bytes / 2**30]) {
      tr.append(text("td", computeNumber(value), "number"));
    }
    const included = `Preprocessing ${c.includes_preprocessing ? "yes" : "no"} · Mapping ${c.includes_mapping ? "yes" : "no"}`;
    tr.append(computeNotes(included, timing.measurement_notes));
    for (const stage of row.compute.training.stages) {
      const line = document.createElement("tr"), cost = stage.compute;
      line.append(computeMethod(row), text("td", stage.id, "method"));
      if (!cost) {
        const source = text("td", `Upstream · ${stage.upstream_reference}`, "method");
        source.colSpan = 5; line.append(source);
      } else {
        line.append(allocationCell(cost), text("td", computeNumber(cost.campaign_wall_time_hours), "number"),
          text("td", computeNumber(cost.aggregate_device_hours), "number"),
          text("td", cost.measurement_basis, cost.measurement_basis === "estimated" ? "secondary-text" : ""),
          computeNotes(cost.cost_scope.replaceAll("_", " "), cost.measurement_notes));
      }
      training.append(line);
    }
  }
}
function renderComparison() {
  const rows = compatibleSelection();
  $("comparison-message").hidden = !!rows.length;
  $("chart-note").hidden = !rows.length;
  $("comparison-message").textContent = selectionMessage();
  $("metric-table").replaceChildren();
  if (!rows.length) {clearChart("score-chart"); clearChart("component-chart"); return;}
  const keys = ["overall_score", "field_score", "force_score", "diagnostic_score"];
  chart("score-chart", "bar", {labels:["Overall", "Fields", "Forces", "Profiles"], datasets:rows.map((row,i) => ({label:row.method_name, data:keys.map((key) => row.metric_values[key]), backgroundColor:colors[i], borderRadius:3}))}, {scales:{y:{min:0,max:100,title:{display:true,text:"Score"}}}});
  const components = state.config.components;
  chart("component-chart", "radar", {labels:components.map((c) => state.config.metrics.find((m) => m.id === c.metric_id).label.split(" — ")), datasets:rows.map((row,i) => ({label:row.method_name, data:components.map((c) => row.component_scores[c.metric_id]), borderColor:colors[i], backgroundColor:colors[i]+"12", borderWidth:2, pointRadius:2, fill:false}))}, {scales:{r:{min:0,max:100,ticks:{stepSize:25,display:false},pointLabels:{font:{size:11}}}}});
  const head = document.createElement("thead"), hr = document.createElement("tr"); hr.append(text("th","Metric"),text("th","Better")); rows.forEach((row) => hr.append(text("th",row.method_name,"number"))); head.append(hr);
  const body = document.createElement("tbody");
  state.config.metrics.forEach((metric) => {const tr = document.createElement("tr"); tr.append(text("td",`${metric.label}${metric.unit ? ` (${metric.unit})` : ""}`), text("td",metric.direction === "higher" ? "Higher" : "Lower")); rows.forEach((row) => tr.append(text("td",format(metricValue(row, metric.id),metric.decimals),"number"))); body.append(tr);});
  $("metric-table").append(head,body);
}
function fillSelect(element, options, previous) {
  element.replaceChildren(); options.forEach(([value,label]) => {const o = text("option",label); o.value = value; element.append(o);});
  if (options.some(([value]) => value === previous)) element.value = previous;
}
function populateCases() {
  const rows = compatibleSelection(), ids = rows.length ? rows[0].test_case_ids : state.config.ground_truth.case_ids;
  const split = $("split-filter").value;
  const visible = rows.length || !split ? ids : state.rows.find((r) => r.split_id === split)?.test_case_ids || ids;
  fillSelect($("profile-case"),visible.map((id) => [id,id]),$("profile-case").value);
  populateStations();
}
function populateStations() {
  const stations = $("profile-panel").value === "cp" ? state.config.cp_rows : state.config.velocity_stations;
  fillSelect($("profile-station"),stations.map((s) => [s,$("profile-panel").value === "cp" ? `Cp row ${s}` : s]),$("profile-station").value);
}
function clearPlot(kind) {
  clearChart(`${kind}-chart`);
  if (kind === "profile") {
    state.profileData = [];
    $("export-profile").disabled = true;
  } else {
    $("region-table").replaceChildren();
  }
}
async function renderPlot(kind, view, load) {
  const request = ++state.request;
  const current = () => request === state.request && state.view === view;
  const message = $(`${kind}-message`), retry = $(`${kind}-retry`);
  clearPlot(kind);
  message.classList.remove("error");
  retry.hidden = true;
  try {
    await load(current, message);
  } catch (error) {
    if (!current()) return;
    clearPlot(kind);
    message.textContent = `Could not load ${kind === "profile" ? "profiles" : "regional diagnostics"}. ${error.message}`;
    message.classList.add("error");
    retry.hidden = false;
  }
}
function renderProfile() { return renderPlot("profile", "profiles", loadProfile); }
async function loadProfile(current, message) {
  const rows = compatibleSelection(), caseId = $("profile-case").value;
  if (!caseId) { message.textContent = "No CFD cases available."; return; }
  if (rows.some((row) => row.evaluation_kind === "demonstration")) {
    message.textContent = "Synthetic results cannot overlay native CFD. Clear the selection to browse CFD.";
    return;
  }
  message.textContent = `Loading ${caseId}… Missing compact references will be downloaded and verified. This can take several minutes.`;
  const truth = await api(`/api/ground-truth/${encodeURIComponent(caseId)}`);
  if (!current()) return;
  const results = await Promise.all(rows.map((row) => api(`/api/submissions/${row.import_id}/profiles/${encodeURIComponent(caseId)}`)));
  if (!current()) return;
  const panel = $("profile-panel").value, station = $("profile-station").value;
  const series = truth.series.find((s) => s.panel === panel && s.station === station);
  if (!series) throw new Error("The selected profile is unavailable.");
  const plotted = [{name:"Native CFD",values:series.truth,color:"#172b40"}];
  results.forEach((result,i) => {const found = result.series.find((s) => s.panel === panel && s.station === station); if (found?.prediction) plotted.push({name:rows[i].method_name,values:found.prediction,color:colors[i]});});
  const velocity = panel === "velocity";
  // Chart.js must detect non-monotonic x; Cp branches and velocity samples are not sorted.
  const datasets = plotted.map((item,i) => ({label:item.name,data:item.values.map((value,index) => velocity ? {x:value,y:series.coordinate[index]} : {x:series.coordinate[index],y:value}),borderColor:item.color,backgroundColor:item.color,borderWidth:i ? 1.5 : 2,pointRadius:0,pointHitRadius:4,spanGaps:false,tension:0}));
  chart("profile-chart","line",{datasets},{scales:{x:{type:"linear",title:{display:true,text:velocity ? series.y_label : series.x_label}},y:{reverse:!velocity,title:{display:true,text:velocity ? series.x_label : series.y_label}}},normalized:false});
  const omitted = rows.filter((row) => velocity && row.prediction_scope === "surface_only").length;
  message.textContent = `${caseId} · ${velocity ? `Station ${station}` : `Cp row ${station}`}${omitted ? ` · ${omitted} surface-only ${omitted === 1 ? "result has" : "results have"} no velocity prediction.` : ""}${!rows.length ? (selectedRows().length ? ` · ${selectionMessage()} Showing CFD only.` : " · Select results to overlay predictions.") : ""}`;
  state.profileData = {caseId,panel,station,coordinate:series.coordinate,plotted};
  $("export-profile").disabled = false;
}
function regionLabel(id) {
  const name = id.replaceAll("_", " ").replace("sdf", "signed-distance")
    .replace("high lift", "high-lift").replace("farfield", "far field");
  return name[0].toUpperCase() + name.slice(1);
}
function renderRegionDefinitions() {
  const container = $("region-definitions");
  container.replaceChildren();
  for (const definition of Object.values(state.config.regional_reports)) {
    const heading = text("p", "");
    heading.append(text("strong", definition.label), ` · ${definition.description}`);
    container.append(heading, text("p", `Surface, in order: ${definition.surface.map(regionLabel).join("; ")}.`),
      text("p", `Volume, in order: ${definition.volume.map(regionLabel).join("; ")}.`));
  }
}
function regionalComparison(reports, field, metric) {
  const first = reports[0];
  // Even identical surface IDs can refer to different coordinate frames.
  if (reports.some((report) => report.schema !== first.schema || report.definition_id !== first.definition_id
      || report.definition_sha256 !== first.definition_sha256)) {
    throw new Error("Cannot compare different regional definitions. Select results with the same regional definition.");
  }
  const definition = state.config.regional_reports[first.schema];
  if (!definition || definition.definition_id !== first.definition_id
      || (definition.definition_id ? !/^[a-f0-9]{64}$/.test(first.definition_sha256) : first.definition_sha256 !== undefined)) {
    throw new Error("Unsupported regional definition for this evaluator.");
  }
  const order = field.startsWith("volume_") ? definition.volume : definition.surface;
  const values = reports.map((report) => {
    const regions = report.fields?.[field];
    if (!Array.isArray(regions) || regions.length !== order.length) {
      throw new Error("Regional diagnostics are incomplete for this field.");
    }
    const byId = new Map(regions.map((region) => [region.region_id, region[metric]]));
    return order.map((id) => {
      const value = byId.get(id);
      if (value !== null && !Number.isFinite(value)) {
        throw new Error("Regional IDs or metrics do not match the evaluator definition.");
      }
      return value;
    });
  });
  return {definition, labels:order.map(regionLabel), values};
}
function renderRegions() { return renderPlot("region", "regions", loadRegions); }
async function loadRegions(current, message) {
  const selection = compatibleSelection();
  const field = $("region-field").value, metric = $("region-metric").value;
  const rows = selection.filter((row) => row.has_regional_diagnostics);
  const eligible = rows.filter((row) => !field.startsWith("volume_") || row.prediction_scope === "surface_and_volume");
  if (!eligible.length) {
    message.textContent = !selection.length ? selectionMessage() : !rows.length ? "Selected results have no regional diagnostics." : "Surface-only results have no volume regional diagnostics. Choose a surface field or a result with volume predictions.";
    return;
  }
  message.textContent = "Loading regional diagnostics…";
  const reports = await Promise.all(eligible.map((row) => api(`/api/submissions/${row.import_id}/regional-diagnostics`)));
  if (!current()) return;
  const {definition, labels, values} = regionalComparison(reports, field, metric);
  const title = $("region-metric").selectedOptions[0].textContent;
  const datasets = eligible.map((row,i) => ({label:row.method_name, data:values[i], backgroundColor:colors[i], borderRadius:3}));
  chart("region-chart", "bar", {labels, datasets}, {scales:{y:{beginAtZero:true, title:{display:true, text:title}}}});
  const omitted = selection.length - eligible.length;
  message.textContent = definition.label + (omitted ? ` · ${omitted} selected ${omitted === 1 ? "result has" : "results have"} no regional diagnostics for this field.` : "");
  const head = document.createElement("thead"), hr = document.createElement("tr"), body = document.createElement("tbody");
  hr.append(text("th", "Region"));
  eligible.forEach((row) => hr.append(text("th", row.method_name, "number")));
  head.append(hr);
  labels.forEach((label,index) => {
    const tr = document.createElement("tr");
    tr.append(text("td", label));
    values.forEach((series) => tr.append(text("td", series[index] === null ? "Undefined" : format(series[index]), "number")));
    body.append(tr);
  });
  $("region-table").append(head, body);
}
async function refresh() {
  const data = await api("/api/submissions"); state.rows = data.submissions;
  const select = $("split-filter"), previous = select.value;
  const choices = [["", "All splits"], ...state.config.splits.map((split) => [split.id, `${split.label} · ${split.case_count} cases`])];
  [...new Set(state.rows.map((row) => row.split_id))].filter((id) => !choices.some(([value]) => value === id)).forEach((id) => choices.push([id, `${id} · custom`]));
  fillSelect(select, choices, previous); renderRows();
}
async function refreshResults(confirmation) {
  status(`${confirmation} Refreshing local results…`);
  try {
    await refresh();
    status(confirmation);
  } catch (error) {
    // A completed import must never be repeated to retry a failed list request.
    status(`${confirmation} Could not refresh results. ${error.message}`, true,
      () => refreshResults(confirmation), "Retry refresh");
  }
}
async function upload(file) {
  if (!file || state.importing) return;
  if (!state.config || !importAvailability(state.config).enabled) return status("Local imports are disabled.", true);
  $("package-file").value = "";
  if (!file.name.toLowerCase().endsWith(".zip")) return status("Choose a submission ZIP file.", true);
  state.importing = true;
  renderImport();
  status(state.config.native_import_enabled
    ? `Verifying ${file.name} locally… Downloading and verifying missing references can take several minutes.`
    : `Importing ${file.name} as an unranked demonstration…`);
  try {
    const data = new FormData();
    data.append("package", file);
    const result = await api("/api/submissions/import", {method:"POST", body:data});
    await refreshResults(`${result.submission.method_name} imported locally.`);
  } catch (error) {
    if (error.httpStatus) {
      status(`Could not import ${file.name}. ${error.message}`, true, () => upload(file), "Retry import");
    } else {
      status(`Could not confirm the import. ${error.message} Check local results before trying again.`, true,
        () => refreshResults("Check whether the result was imported."), "Refresh results");
    }
  } finally {
    state.importing = false;
    renderImport();
  }
}
function exportProfile() {
  const data = state.profileData; if (!data.coordinate) return;
  const csv = (value) => { const safe = typeof value === "string" && /^[\s]*[=+@-]/.test(value) ? `'${value}` : value; return `"${String(safe ?? "").replaceAll('"','""')}"`; };
  const lines = [["coordinate",...data.plotted.map((item) => item.name)].map(csv).join(",")];
  data.coordinate.forEach((value,index) => lines.push([value,...data.plotted.map((item) => item.values[index])].map(csv).join(",")));
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")],{type:"text/csv"})), link = document.createElement("a"); link.href=url; link.download=`hlpw6-${data.caseId}-${data.panel}-${data.station}.csv`; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
}
function bindControls() {
  ["split-filter", "scope-filter", "latest-only"].forEach((id) => $(id).addEventListener("change", renderRows));
  $("search").addEventListener("input", renderRows);
  document.querySelectorAll(".tabs button").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
  $("browse-profiles").addEventListener("click", () => showView("profiles"));
  $("choose-package").addEventListener("click", () => $("package-file").click());
  $("package-file").addEventListener("change", (event) => upload(event.target.files[0]));
  $("profile-panel").addEventListener("change", () => { populateStations(); renderProfile(); });
  ["profile-case", "profile-station"].forEach((id) => $(id).addEventListener("change", renderProfile));
  ["region-field", "region-metric"].forEach((id) => $(id).addEventListener("change", renderRegions));
  $("profile-retry").addEventListener("click", renderProfile);
  $("region-retry").addEventListener("click", renderRegions);
  $("export-profile").addEventListener("click", exportProfile);
}
function bindDropZone() {
  const drop = $("drop-zone");
  ["dragenter", "dragover"].forEach((name) => drop.addEventListener(name, (event) => {
    event.preventDefault();
    if (!$("package-file").disabled) drop.classList.add("drag-over");
  }));
  drop.addEventListener("dragleave", () => drop.classList.remove("drag-over"));
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("drag-over");
    if (!$("package-file").disabled) upload(event.dataTransfer.files[0]);
  });
}
async function start() {
  status("Loading local results…");
  try {
    state.config = await api("/api/config");
    $("evaluator-version").textContent = state.config.evaluator_version;
    renderMetricDefinitions();
    renderRegionDefinitions();
    await refresh();
  } catch (error) {
    status(`Could not load the local dashboard. ${error.message}`, true, start);
    return;
  }
  bindControls();
  renderImport();
  status("");
}
bindDropZone();
start();
