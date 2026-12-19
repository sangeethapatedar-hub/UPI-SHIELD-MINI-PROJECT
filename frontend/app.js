const form = document.getElementById("url-form");
const status = document.getElementById("status");
const results = document.getElementById("results");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = document.getElementById("url-input").value.trim();
  status.textContent = "Analyzing URL...";
  results.classList.add("hidden");

  try {
    const response = await fetch("/analyze-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "URL analysis failed");
    renderResults(data);
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
  }
});

const qrForm = document.getElementById("qr-form");
qrForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById("qr-input");
  const file = fileInput.files[0];
  if (!file) {
    status.textContent = "Please select a QR image.";
    return;
  }

  status.textContent = "Scanning QR code...";
  results.classList.add("hidden");
  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/scan-qr", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "QR analysis failed");
    if (data.qr_type !== "website_url") {
      throw new Error("This QR code does not contain a supported website URL.");
    }

    renderResults({
      url: data.url_analysis.url,
      prediction: data.url_analysis,
      shap_headline: data.shap_headline,
      shap_summary: data.shap_summary,
    });
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
  }
});

function renderResults(data) {
  const prediction = data.prediction;
  const shap = prediction.shap_explanation || {};
  const topFeatures = shap.top_features || [];
  const classification = prediction.classification;

  document.getElementById("analysed-url").textContent = data.url;
  const classificationElement = document.getElementById("classification");
  classificationElement.textContent = classification;
  classificationElement.className =
    "classification " + (classification === "LEGITIMATE" ? "legitimate" : "");

  document.getElementById("catboost-probability").textContent =
    formatProbability(prediction.catboost_probability);
  document.getElementById("urlnet-probability").textContent =
    formatProbability(prediction.urlnet_probability);
  document.getElementById("hybrid-probability").textContent =
    formatProbability(prediction.phishing_probability);

  renderFeatureChart(topFeatures);
  renderWaterfall(shap, topFeatures);
  renderSummary(data, topFeatures);
  results.classList.remove("hidden");
}

function formatProbability(value) {
  return value === null || value === undefined ? "-" : `${Number(value).toFixed(2)}%`;
}

function renderFeatureChart(topFeatures) {
  const chart = document.getElementById("feature-chart");
  chart.innerHTML = "";
  if (!topFeatures.length) {
    chart.textContent = "No valid SHAP contributions are available.";
    return;
  }

  const maximum = Math.max(...topFeatures.map((item) => Math.abs(item.shap_value)), 0.000001);
  topFeatures.forEach((item) => {
    const row = document.createElement("div");
    row.className = "feature-row";

    const name = document.createElement("div");
    name.className = "feature-name";
    name.title = item.feature;
    name.textContent = item.feature;

    const track = document.createElement("div");
    track.className = "bar-track";
    const bar = document.createElement("div");
    bar.className =
      "bar " + (item.shap_value >= 0 ? "positive" : "negative");
    bar.style.width = `${Math.max(2, (Math.abs(item.shap_value) / maximum) * 100)}%`;
    track.appendChild(bar);

    const value = document.createElement("div");
    value.className = "shap-value";
    value.textContent = `${item.shap_value >= 0 ? "+" : ""}${item.shap_value.toFixed(4)}`;

    row.append(name, track, value);
    chart.appendChild(row);
  });
}

function renderWaterfall(shap, topFeatures) {
  const waterfall = document.getElementById("waterfall");
  waterfall.innerHTML = "";
  if (!topFeatures.length) {
    waterfall.textContent = "No valid SHAP contributions are available.";
    return;
  }

  const items = [
    { feature: "Baseline", shap_value: 0, actual_value: shap.baseline },
    ...topFeatures,
  ];
  const maxHeight = 180;
  const maximum = Math.max(
    ...items.slice(1).map((item) => Math.abs(item.shap_value)),
    0.000001
  );

  items.forEach((item, index) => {
    const column = document.createElement("div");
    column.className = "waterfall-item";

    const value = document.createElement("div");
    value.className = "waterfall-value";
    value.textContent = index === 0
      ? `Base ${Number(item.actual_value).toFixed(2)}`
      : `${item.shap_value >= 0 ? "+" : ""}${item.shap_value.toFixed(3)}`;

    const bar = document.createElement("div");
    bar.className = "waterfall-bar";
    if (index === 0) {
      bar.style.height = "15px";
      bar.style.background = "#72a7ff";
    } else {
      bar.style.height = `${Math.max(8, (Math.abs(item.shap_value) / maximum) * maxHeight)}px`;
      bar.style.background = item.shap_value >= 0 ? "#ef6262" : "#56c596";
    }

    const label = document.createElement("div");
    label.className = "waterfall-label";
    label.textContent = item.feature;

    column.append(value, bar, label);
    waterfall.appendChild(column);
  });
}

function renderSummary(data, topFeatures) {
  const prediction = data.prediction;
  const title = document.getElementById("summary-title");
  const list = document.getElementById("summary-list");
  title.textContent =
    data.shap_headline ||
    (prediction.classification === "PHISHING"
      ? "SHAP - Why was this URL flagged?"
      : "SHAP - Why was this URL considered legitimate?");
  list.innerHTML = "";
  if (data.shap_summary && data.shap_summary.length) {
    data.shap_summary.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      list.appendChild(li);
    });
    return;
  }

  const positive = topFeatures.filter((item) => item.shap_value >= 0);
  const negative = topFeatures.filter((item) => item.shap_value < 0);

  if (positive.length) {
    positive.slice(0, 3).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = `${item.explanation} This feature increased the CatBoost phishing contribution.`;
      list.appendChild(li);
    });
  }
  if (negative.length) {
    negative.slice(0, 2).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = `${item.explanation} This feature decreased the CatBoost phishing contribution.`;
      list.appendChild(li);
    });
  }
  if (!list.children.length) {
    const li = document.createElement("li");
    li.textContent = "No individual SHAP feature contributions were available.";
    list.appendChild(li);
  }
}
