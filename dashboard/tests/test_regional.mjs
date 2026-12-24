import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

const app = readFileSync(new URL("../web/app.js", import.meta.url), "utf8");
const html = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
const v1 = "hlpw6-aiml-regional-aggregate-v1";
const v2 = "hlpw6-aiml-regional-aggregate-v2";
const surface = ["nacelle_installation_envelope_proxy", "inboard_high_lift_envelope_proxy",
  "outboard_high_lift_envelope_proxy", "fuselage_tail_and_remaining"];
const definitions = {
  [v1]: {label:"Legacy regions (v1)", surface, volume:["near_airframe_sdf_band",
    "aft_airframe_wake_envelope_proxy", "near_aircraft_flow_envelope", "farfield_and_remaining"]},
  [v2]: {label:"Coordinate regions (v2)", definition_id:"hiliftaeroml-coordinate-regions-v2",
    surface, volume:["tight_airframe_envelope", "aft_airframe_wake_envelope",
      "surrounding_flow_envelope", "farfield_and_remaining"]},
};
const primary = "case_mean_whole_support_normalized_rmse_percent";
function report(schema) {
  const regions = (ids) => ids.map((region_id, i) => ({
    region_id, [primary]:[0, null, 2.5, 4][i], error_share_percent:25,
    pooled_relative_l2_percent:10 + i, case_mean_relative_l2_percent:20 + i,
  }));
  const result = {schema, fields:{surface_pressure:regions(surface), volume_velocity:regions(definitions[schema].volume)}};
  if (schema === v2) {
    result.definition_id = definitions[v2].definition_id;
    result.definition_sha256 = "a".repeat(64);
  }
  return result;
}

function dashboard(regional_reports = definitions) {
  const elements = new Map();
  const createElement = () => ({
    value:"", classList:{add() {}, remove() {}, toggle() {}}, addEventListener() {},
    children:[], append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
  });
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, createElement());
    return elements.get(id);
  };
  const context = vm.createContext({
    document:{getElementById:get, createElement}, fetch:() => new Promise(() => {}),
    Chart:class { constructor(_, config) { this.data = config.data; } destroy() {} },
  });
  vm.runInContext(app, context);
  const state = vm.runInContext("state", context);
  state.config = {regional_reports};
  state.view = "regions";
  state.rows = [{import_id:"a", method_name:"A", prediction_scope:"surface_and_volume", has_regional_diagnostics:true}];
  state.selected.add("a");
  get("region-field").value = "volume_velocity";
  get("region-metric").value = primary;
  get("region-metric").selectedOptions = [{textContent:"Mean regional RMSE / whole-field truth RMS (%)"}];
  return {state, context, get};
}

test("v1-only configuration renders the signed-distance band and rejects coordinate reports", () => {
  const {context} = dashboard({[v1]:definitions[v1]});
  const compare = (schema) => context.regionalComparison([report(schema)], "volume_velocity", primary);
  assert.match(compare(v1).labels[0], /signed-distance band/);
  assert.throws(() => compare(v2), /Unsupported regional definition/);
});

test("v2 chart and table use coordinate labels, preserve zeros and distinguish undefined ratios", async () => {
  const {state, context, get} = dashboard();
  const data = report(v2);
  data.fields.volume_velocity.reverse();
  context.fetch = async () => ({ok:true, json:async () => data});
  await context.renderRegions();
  const chart = state.charts["region-chart"].data;
  assert.deepEqual(Array.from(chart.labels), ["Tight airframe envelope", "Aft airframe wake envelope",
    "Surrounding flow envelope", "Far field and remaining"]);
  assert.deepEqual(Array.from(chart.datasets[0].data), [0, null, 2.5, 4]);
  const rows = get("region-table").children[1].children;
  assert.equal(rows[0].children[1].textContent, "0.000");
  assert.equal(rows[1].children[1].textContent, "Undefined");
  assert.match(get("region-message").textContent, /Coordinate regions/);

  data.fields.volume_velocity[0].region_id = "near_airframe_sdf_band";
  await context.renderRegions();
  assert.match(get("region-message").textContent, /do not match/);
  assert.equal(get("region-retry").hidden, false);
  assert.equal(state.charts["region-chart"], undefined);
  assert.equal(get("region-table").children.length, 0);
});

test("surface IDs alone cannot establish matching definitions", () => {
  const {context} = dashboard();
  const compare = (other) => context.regionalComparison([report(v2), other], "surface_pressure", primary);
  assert.throws(() => compare(report(v1)), /different regional definitions/);
  assert.throws(() => compare({...report(v2), definition_sha256:"b".repeat(64)}), /different regional definitions/);
  assert.throws(() => compare({...report(v2), definition_id:"other"}), /different regional definitions/);
  const duplicate = report(v2);
  duplicate.fields.surface_pressure[1].region_id = surface[0];
  assert.throws(() => compare(duplicate), /do not match/);
});

test("the selector uses the four aggregate percentages without rescaling or pooling them again", () => {
  const {context} = dashboard();
  const select = html.split('id="region-metric"')[1].split("</select>")[0];
  const metrics = Array.from(select.matchAll(/option value="([^"]+)"/g), (match) => match[1]);
  assert.deepEqual(metrics, [primary, "error_share_percent", "pooled_relative_l2_percent", "case_mean_relative_l2_percent"]);
  for (const schema of [v1, v2]) {
    const second = report(schema);
    second.fields.surface_pressure.reverse();
    const results = metrics.map((metric) => context.regionalComparison([report(schema), second], "surface_pressure", metric));
    assert.deepEqual(results.map(({values}) => values[1][2]), [2.5, 25, 12, 22]);
    assert.equal(results[0].labels[1], "Inboard high-lift envelope proxy");
  }
});

test("overall display uses the evaluator's rounded value; unsubmitted volume errors stay null", () => {
  const {context} = dashboard();
  const metricValue = vm.runInContext("metricValue", context);
  const row = {displayed_score:50.1, metric_values:{overall_score:50.05, volume_velocity_rel_l2:null}};
  assert.equal(metricValue(row, "overall_score"), 50.1);
  assert.equal(metricValue(row, "volume_velocity_rel_l2"), null);
});
