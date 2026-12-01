/* 升级版交互演示：读取 Python 导出的模型，在浏览器里做同样的推理。 */
"use strict";

let data = null;
let datasetFile = "model.json";
let modelKey = "default";
let caseIndex = 0;
let evidence = {};
let ageValue = "18–39";
let sexValue = "男";
let revealed = false;
let initialized = false;

const $ = (id) => document.getElementById(id);
const fmt = (p) => p >= 0.001 ? (p * 100).toFixed(2) + "%" : (p * 100).toExponential(1) + "%";
const valueText = (v) => v === 1 ? "是" : v === 0 ? "否" : v === "u" || v === undefined ? "不知道" : String(v);
const labelName = (k) => data.labels[k] || k;

async function loadModel(file) {
  const response = await fetch(file);
  if (!response.ok) throw new Error("无法加载 " + file);
  data = await response.json();
  datasetFile = file;
  if (!data.models[modelKey]) modelKey = "default";
  const params = new URLSearchParams(location.search);
  if (!initialized) {
    const mk = params.get("model");
    if (mk && data.models[mk]) modelKey = mk;
    $("datasetSelect").value = datasetFile;
    $("modelSelect").value = modelKey;
  }
  caseIndex = Math.min(caseIndex, data.cases.length - 1);
  buildCaseList();
  buildEvidenceControls();
  buildAgeOptions();
  loadCase(caseIndex);
  const wantedCase = params.get("case");
  if (!initialized && wantedCase) {
    const i = data.cases.findIndex((c) => c.id === wantedCase);
    if (i >= 0) loadCase(i);
  }
  const hide = params.get("hide");
  if (!initialized && hide) {
    hide.split(",").forEach((f) => { if (f in evidence) evidence[f] = "u"; });
    render();
  }
  if (!initialized && params.get("reveal") === "1") { revealed = true; render(); }
  initialized = true;
  renderEvaluation();
  renderRules();
  $("notice").textContent = data.meta.notice;
}

function buildCaseList() {
  const box = $("caseList");
  box.innerHTML = "";
  data.cases.forEach((c, i) => {
    const positive = data.featureOrder.filter((f) => c.evidence[f] === 1).length;
    const btn = document.createElement("button");
    btn.className = "case-btn" + (c.id.startsWith("featured") ? " featured" : "");
    const tag = c.sourceId ? `<em>重点 · ${c.sourceId}</em>` : "";
    btn.innerHTML = `<b>${c.id}</b><small>${c.age} · ${c.sex} · ${positive} 项阳性</small>${tag}`;
    btn.onclick = () => loadCase(i);
    box.appendChild(btn);
  });
}

function loadCase(index) {
  caseIndex = index;
  revealed = false;
  const c = data.cases[index];
  evidence = Object.fromEntries(data.featureOrder.map((f) => [f, c.evidence[f]]));
  ageValue = c.age;
  sexValue = c.sex;
  $("ageSelect").value = ageValue;
  $("sexSelect").value = sexValue;
  [...$("caseList").children].forEach((b, i) => b.classList.toggle("active", i === index));
  render();
}

function buildEvidenceControls() {
  const box = $("evidenceGrid");
  box.innerHTML = "";
  data.featureOrder.forEach((f) => {
    const row = document.createElement("div");
    row.className = "ev-row";
    const name = document.createElement("span");
    name.className = "ev-name";
    if (["E_79", "E_123", "E_222", "E_41"].includes(f)) name.classList.add("risk");
    name.textContent = data.features[f];
    const tri = document.createElement("div");
    tri.className = "tri";
    [["1", "是"], ["0", "否"], ["u", "不知道"]].forEach(([v, text]) => {
      const b = document.createElement("button");
      b.dataset.v = v;
      b.textContent = text;
      b.onclick = () => { evidence[f] = v === "u" ? "u" : Number(v); render(); };
      tri.appendChild(b);
    });
    row.append(name, tri);
    box.appendChild(row);
  });
}

function buildAgeOptions() {
  const select = $("ageSelect");
  select.innerHTML = "";
  ["未成年", "18–39", "40–64", "65+", "未知"].forEach((v) => {
    const o = document.createElement("option");
    o.value = v; o.textContent = v; select.appendChild(o);
  });
  select.onchange = () => { ageValue = select.value; render(); };
  $("sexSelect").onchange = () => { sexValue = $("sexSelect").value; render(); };
}

function inferBN(model, ev) {
  const labels = Object.keys(data.labels);
  const scores = labels.map((_, i) => model.prior[i]);
  for (const f of data.featureOrder) {
    const v = ev[f];
    if (v !== 0 && v !== 1) continue;
    for (let i = 0; i < labels.length; i++) scores[i] *= model.likelihood[f][String(v)][i];
  }
  const z = scores.reduce((a, b) => a + b, 0);
  const posterior = labels.map((k, i) => [k, z > 0 ? scores[i] / z : 0])
    .sort((a, b) => b[1] - a[1]);
  return { posterior, z };
}

function contributions(model, topKey, ev) {
  const labels = Object.keys(data.labels);
  const ti = labels.indexOf(topKey);
  const out = [];
  for (const f of data.featureOrder) {
    const v = ev[f];
    if (v !== 0 && v !== 1) continue;
    const pTop = model.likelihood[f][String(v)][ti];
    let pMix = 0;
    for (let i = 0; i < labels.length; i++) pMix += model.prior[i] * model.likelihood[f][String(v)][i];
    const value = Math.log(Math.max(pTop, 1e-12)) - Math.log(Math.max(pMix, 1e-12));
    out.push({ name: data.features[f], value });
  }
  return out.sort((a, b) => b.value - a.value).slice(0, 5);
}

function walkTree(node, ev) {
  const path = [];
  while (node && node.feature) {
    const f = node.feature;
    const value = f === "age" ? ageValue : f === "sex" ? sexValue : ev[f];
    const child = node.children[String(value)];
    path.push({ feature: f, value, fallback: !child });
    if (!child) break;
    node = child;
  }
  return { node, path };
}

function featureLabel(f) {
  if (f === "age") return "年龄段";
  if (f === "sex") return "性别";
  return data.features[f] || f;
}

function render() {
  if (!data) return;
  const model = data.models[modelKey];
  const labels = Object.keys(data.labels);
  const observed = data.featureOrder.filter((f) => evidence[f] === 0 || evidence[f] === 1);
  const hidden = data.featureOrder.length - observed.length;
  $("statHidden").textContent = hidden;
  $("statEvidence").textContent = observed.length;
  $("statNodes").textContent = 1 + data.featureOrder.length;
  $("evidenceCount").textContent = `${observed.length} / ${data.featureOrder.length}`;

  document.querySelectorAll(".ev-row").forEach((row, i) => {
    const f = data.featureOrder[i];
    row.querySelectorAll("button").forEach((b) => {
      const v = b.dataset.v;
      b.classList.toggle("on", (v === "u" && evidence[f] === "u") || (v !== "u" && evidence[f] === Number(v)));
    });
  });

  const t0 = performance.now();
  const { posterior, z } = inferBN(model, evidence);
  const ms = performance.now() - t0;
  $("inferTime").textContent = `精确推理 ${ms.toFixed(2)} ms`;
  $("zValue").textContent = z.toExponential(3);
  $("hiddenCount").textContent = hidden;
  $("bnTop").textContent = labelName(posterior[0][0]);

  const bars = $("posteriorBars");
  bars.innerHTML = "";
  posterior.forEach(([key, p], i) => {
    const li = labels.indexOf(key);
    const prior = model.prior[li];
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<span>${labelName(key)}</span>
      <div class="bar-track"><div class="bar-fill ${i === 0 ? "top" : ""}" style="width:${(p * 100).toFixed(5)}%"></div>
      <div class="prior-tick" style="left:${(prior * 100).toFixed(4)}%" title="先验 ${fmt(prior)}"></div></div>
      <span class="bar-num">${fmt(p)}</span>`;
    bars.appendChild(row);
  });

  const contrib = contributions(model, posterior[0][0], evidence);
  const max = Math.max(...contrib.map((c) => Math.abs(c.value)), 0.01);
  $("contributionList").innerHTML = contrib.length
    ? contrib.map((c) => `<div class="contrib-row"><span>${c.name}</span>
        <div class="contrib-track"><div class="contrib-fill" style="width:${(Math.abs(c.value) / max * 100).toFixed(1)}%"></div></div>
        <span class="contrib-val">${c.value >= 0 ? "+" : ""}${c.value.toFixed(2)}</span></div>`).join("")
    : '<p class="tip">当前没有已观测证据。</p>';

  const { node, path } = walkTree(model.tree, evidence);
  $("treePath").innerHTML = path.length
    ? path.map((s) => `<li class="${s.fallback ? "fallback" : ""}"><code>${featureLabel(s.feature)}</code> = ${valueText(s.value)}${s.fallback ? " → 缺失，回退到当前节点多数类" : ""}</li>`).join("")
    : "<li>根节点直接给出分类</li>";
  $("treeTop").textContent = labelName(node.label);
  $("treeConf").textContent = ((node.counts[node.label] / node.n) * 100).toFixed(1) + "%";
  const size = model.treeSize;
  $("treeSize").textContent = `${size.nodes} 节点 / ${size.leaves} 叶 / 深度 ${size.depth}`;

  const c = data.cases[caseIndex];
  $("caseMeta").textContent = `${c.id} · ${c.age} · ${c.sex}`;
  const gold = $("goldLabel");
  if (revealed) {
    const match = posterior[0][0] === c.label ? "与 Top-1 一致" : "Top-1 未命中";
    gold.textContent = `${labelName(c.label)}（${match}）`;
  } else {
    gold.textContent = "点击揭晓";
  }
}

function renderEvaluation() {
  const ev = data.evaluation || {};
  const cards = $("evalCards");
  cards.innerHTML = "";
  Object.entries(ev).forEach(([name, metrics]) => {
    const div = document.createElement("div");
    div.className = "eval-card";
    div.innerHTML = `<span>${name}</span><b>${(metrics.accuracy * 100).toFixed(1)}%</b>`;
    cards.appendChild(div);
  });
  const matrix = ev["贝叶斯网络"] && ev["贝叶斯网络"].matrix;
  const names = Object.values(data.labels);
  $("matrixWrap").innerHTML = matrix
    ? "<table><thead><tr><th>真实 / 预测</th>" + names.map((n) => `<th>${n}</th>`).join("") + "</tr></thead><tbody>"
      + matrix.map((row, i) => `<tr><th>${names[i]}</th>` + row.map((v) => `<td>${v}</td>`).join("") + "</tr>").join("")
      + "</tbody></table>"
    : "<p class='tip'>未预计算评估结果。</p>";
}

function renderRules() {
  const model = data.models[modelKey];
  $("ruleList").innerHTML = model.rules.map((r) => {
    const cond = r.conditions.length
      ? r.conditions.map(([f, v]) => `${featureLabel(f)} = ${valueText(v)}`).join(" AND ")
      : "TRUE";
    return `<li>IF ${cond} THEN ${labelName(r.label)}（覆盖 ${r.n} 条，置信度 ${(r.confidence * 100).toFixed(1)}%）</li>`;
  }).join("");
}

function bindControls() {
  $("datasetSelect").onchange = (e) => loadModel(e.target.value).catch(showError);
  $("modelSelect").onchange = (e) => { modelKey = e.target.value; renderRules(); render(); };
  $("revealBtn").onclick = () => { revealed = !revealed; render(); };
  $("clearBtn").onclick = () => { data.featureOrder.forEach((f) => evidence[f] = "u"); render(); };
  $("fullBtn").onclick = () => loadCase(caseIndex);
  $("hideBtn").onclick = () => {
    const idx = data.featureOrder.map((_, i) => i).sort(() => Math.random() - 0.5).slice(0, 4);
    idx.forEach((i) => evidence[data.featureOrder[i]] = "u");
    render();
  };
  $("exportBtn").onclick = () => {
    const model = data.models[modelKey];
    const { posterior, z } = inferBN(model, evidence);
    const { node, path } = walkTree(model.tree, evidence);
    const payload = {
      notice: data.meta.notice, dataset: data.meta.dataset, case: data.cases[caseIndex].id,
      model: modelKey, evidence: { ...evidence, age: ageValue, sex: sexValue },
      posterior: posterior.map(([k, p]) => ({ disease: labelName(k), probability: p })),
      normalizer: z, treePrediction: labelName(node.label), treePath: path,
      gold: revealed ? labelName(data.cases[caseIndex].label) : "hidden",
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url; a.download = `diagnosis-${data.cases[caseIndex].id}.json`; a.click();
    URL.revokeObjectURL(url);
  };
}

function showError(err) {
  $("notice").textContent = "加载失败：" + err.message + "。请通过本地 HTTP 服务打开页面（python -m http.server 8000 --directory web）。";
}

const initialParams = new URLSearchParams(location.search);
const initialDataset = initialParams.get("dataset");
if (initialDataset === "full" || initialDataset === "model-full.json") datasetFile = "model-full.json";
bindControls();
loadModel(datasetFile).catch(showError);
