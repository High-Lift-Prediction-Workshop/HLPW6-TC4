const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function dashboard() {
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, {
      value: "", checked: false, textContent: "", classList: {toggle() {}, add() {}, remove() {}},
      replaceChildren() {}, append() {}, setAttribute() {},
      addEventListener(event, handler) { this[event] = handler; },
    });
    return elements.get(id);
  };
  const context = vm.createContext({
    document: {getElementById: element, querySelectorAll: () => [], createElement: () => ({})},
    FormData: class { append(name, file) { this[name] = file; } },
    Chart: class { constructor(canvas, config) { this.data = config.data; } destroy() {} },
    // Hold initial loading so tests can exercise view states without network or Chart.js.
    fetch: () => new Promise(() => {}),
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), context);
  const run = (code) => vm.runInContext(code, context);
  run(`state.rows = [
    {import_id:"a", split_id:"full", training_case_set_sha256:"train", validation_case_set_sha256:"valid", case_set_sha256:"test", evaluator_version:"v1", method_name:"A", submission_id:"a", metric_values:{overall_score:60}, prediction_scope:"surface_only", training_regime:"from_scratch"},
    {import_id:"b", split_id:"full", training_case_set_sha256:"train", validation_case_set_sha256:"valid", case_set_sha256:"test", evaluator_version:"v1", method_name:"B", submission_id:"b", metric_values:{overall_score:90}, prediction_scope:"surface_and_volume", training_regime:"pretrained_official_train"}
  ]; state.selected = new Set(["a", "b"]);`);
  return {run, element, context};
}

test("scope and training labels do not prevent matching-case comparisons", () => {
  const {run} = dashboard();
  assert.equal(run("compatibleSelection().length"), 2);
});

for (const [key, label] of Object.entries({split_id:"splits", training_case_set_sha256:"training cases", validation_case_set_sha256:"validation cases", case_set_sha256:"test cases", evaluator_version:"evaluator versions"})) {
  test(`comparison identifies mismatched ${label}`, () => {
    const {run} = dashboard();
    run(`state.rows[1][${JSON.stringify(key)}] = "different";`);
    assert.equal(run("compatibleSelection().length"), 0);
    assert.equal(run("selectionMessage()"), `Cannot compare: ${label} do not match. Select matching results.`);
  });
}

test("comparison lists multiple mismatches and explains an empty selection", () => {
  const {run} = dashboard();
  run('state.rows[1].case_set_sha256 = "changed"; state.rows[1].evaluator_version = "v2";');
  assert.match(run("selectionMessage()"), /test cases, evaluator versions do not match/);
  run("state.selected.clear()");
  assert.equal(run("selectionMessage()"), "Select results in the Results tab.");
});

for (const [native, demo, enabled, label] of [
  [false, false, false, "Imports disabled"],
  [false, true, true, "Choose demo ZIP"],
  [true, false, true, "Choose submission ZIP"],
  [true, true, true, "Choose submission ZIP"],
]) {
  test(`import controls: native=${native}, demo=${demo}`, () => {
    const {run, element} = dashboard();
    run(`state.config = {native_import_enabled:${native}, allow_demonstration:${demo}}; renderImport();`);
    assert.equal(element("choose-package").disabled, !enabled);
    assert.equal(element("package-file").disabled, !enabled);
    assert.equal(element("choose-package").textContent, label);
  });
}

test("dropping a ZIP while local imports are disabled does not submit it", async () => {
  const {run, element} = dashboard();
  run("state.config = {native_import_enabled:false, allow_demonstration:false}; fetch = () => {throw new Error('Unexpected upload');};");
  await run('upload({name:"result.zip"})');
  assert.match(element("status").textContent, /imports are disabled/);
});

test("regional messages distinguish missing reports, scope and incompatible selection", async () => {
  const {run, element} = dashboard();
  element("region-field").value = "volume_pressure";
  await run("renderRegions()");
  assert.equal(element("region-message").textContent, "Selected results have no regional diagnostics.");
  run('state.rows.forEach((row) => {row.has_regional_diagnostics = true; row.prediction_scope = "surface_only";});');
  await run("renderRegions()");
  assert.match(element("region-message").textContent, /Surface-only results have no volume/);
  run('state.rows[1].training_case_set_sha256 = "different";');
  await run("renderRegions()");
  assert.match(element("region-message").textContent, /training cases do not match/);
});

const response = (value, status = 200) => ({ok:status === 200, status, json:async () => value});

test("a slow native import blocks repeat choices and drops; a failed download can be retried", async () => {
  const {run, element, context} = dashboard();
  run("state.config = {native_import_enabled:true}; renderImport(); bindControls();");
  assert.match(element("import-help").textContent, /evaluator locally/);
  const requests = [];
  context.fetch = (url, options) => new Promise((resolve) => requests.push({url, options, resolve}));
  const file = {name:"result.zip"};
  const pending = element("package-file").change({target:{files:[file]}});
  assert.equal(element("choose-package").disabled, true);
  assert.equal(element("package-file").disabled, true);
  assert.match(element("status").textContent, /Downloading and verifying/);
  element("drop-zone").drop({preventDefault() {}, dataTransfer:{files:[file]}});
  const duplicate = context.upload(file);
  assert.equal(requests.length, 1);
  await duplicate;
  assert.equal(requests[0].url, "/api/submissions/import");
  assert.equal(requests[0].options.method, "POST");
  assert.equal(requests[0].options.body.package, file);
  requests[0].resolve(response({detail:"Reference download failed"}, 503));
  await pending;
  assert.equal(element("choose-package").disabled, false);
  assert.equal(element("package-file").disabled, false);
  assert.match(element("status").textContent, /Reference download failed/);
  assert.equal(element("status-retry").hidden, false);
  const retry = element("status-retry").onclick();
  assert.equal(element("status-retry").hidden, true);
  assert.equal(requests[1].options.body.package, file);
  context.refresh = async () => {};
  requests[1].resolve(response({submission:{method_name:"A"}}));
  await retry;
  assert.match(element("status").textContent, /A imported locally/);
});

test("retrying the results list never repeats a successful import", async () => {
  const {run, element, context} = dashboard();
  run("state.config = {native_import_enabled:true};");
  const paths = [];
  context.fetch = async (url) => {
    paths.push(url);
    return url.endsWith("/import") ? response({submission:{method_name:"A"}}) : response({detail:"Unavailable"}, 503);
  };
  await context.upload({name:"result.zip"});
  assert.match(element("status").textContent, /A imported locally.*Unavailable/);
  await element("status-retry").onclick();
  assert.deepEqual(paths, ["/api/submissions/import", "/api/submissions", "/api/submissions"]);
});

test("changing cases clears old plots and CSV, ignores late errors and retries the current case", async () => {
  const {run, element, context} = dashboard();
  run('state.view = "profiles"; state.selected.clear(); bindControls(); status("Import in progress");');
  element("profile-panel").value = "cp";
  element("profile-station").value = "A";
  const truth = {series:[{panel:"cp", station:"A", truth:[1, 2, null, 3], coordinate:[2, 1, null, 4]}]};
  context.fetch = async () => response(truth);
  element("profile-case").value = "first";
  await context.renderProfile();
  assert.equal(element("export-profile").disabled, false);
  const dataset = run('state.charts["profile-chart"].data.datasets[0]');
  assert.notEqual(dataset.parsing, false);
  assert.equal(dataset.spanGaps, false);
  assert.deepEqual(Array.from(dataset.data, point => point.x), [2, 1, null, 4]);
  assert.ok(run('state.charts["profile-chart"]'));

  let finish;
  context.fetch = () => new Promise((resolve) => { finish = resolve; });
  element("profile-case").value = "slow";
  const pending = context.renderProfile();
  assert.match(element("profile-message").textContent, /Loading slow/);
  assert.equal(element("export-profile").disabled, true);
  assert.equal(run("state.profileData.coordinate"), undefined);
  assert.equal(run('state.charts["profile-chart"]'), undefined);

  element("profile-case").value = "latest";
  context.fetch = async () => response({detail:"Verification failed"}, 503);
  await context.renderProfile();
  assert.match(element("profile-message").textContent, /Verification failed/);
  assert.equal(element("profile-retry").hidden, false);
  context.fetch = async () => response(truth);
  await element("profile-retry").click();
  finish(response({detail:"Stale error"}, 503));
  await pending;
  assert.equal(run("state.profileData.caseId"), "latest");
  assert.match(element("profile-message").textContent, /^latest/);
  assert.equal(element("profile-retry").hidden, true);
  assert.equal(element("export-profile").disabled, false);
  assert.equal(element("status").textContent, "Import in progress");
});

test("compute comparison requires matching full workloads and confirmed hardware", () => {
  const {run} = dashboard();
  run(`for (const row of state.rows) {
    row.compute = {inference_compute:{accelerator:{type:"gpu",vendor:"NVIDIA",model:"A100"},
      devices_per_job:1, max_concurrent_device_count:2, execution:{precision:"fp32"},
      includes_preprocessing:true, includes_mapping:true}};
    row.compute_summary = {cases_per_second:1}; row.displayed_score = 60;
  }`);
  assert.equal(run("computeComparable(state.rows)"), false);
  run('state.rows[1].prediction_scope = "surface_only"');
  assert.equal(run("computeComparable(state.rows)"), true);
  assert.equal(run("rankRows(state.rows).get('b')"), 1);
  for (const [key, value] of [["accelerator.model", "H100"], ["accelerator.vendor", null],
    ["devices_per_job", null], ["max_concurrent_device_count", 4], ["execution.precision", "fp16"],
    ["includes_mapping", false], ["includes_preprocessing", false]]) {
    const prop = "state.rows[1].compute.inference_compute." + key;
    const old = run(prop);
    run(prop + " = " + JSON.stringify(value));
    assert.equal(run("computeComparable(state.rows)"), false, key);
    run(prop + " = " + JSON.stringify(old));
  }
  run("state.rows[1].compute = null; state.rows[1].compute_summary = null");
  assert.equal(run("computeComparable(state.rows)"), false);
  assert.equal(run("rankRows(state.rows).has('b')"), false);
  assert.equal(run("computeNumber(null)"), "—");
  assert.equal(run("computeNumber(0.000013)"), "0.000013");
});
