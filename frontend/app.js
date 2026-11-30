const money = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});

const fields = {
  nSims: document.getElementById("n-sims"),
  nLoans: document.getElementById("n-loans"),
  rho: document.getElementById("rho"),
  lgd: document.getElementById("lgd"),
};

const readouts = {
  nSims: document.getElementById("n-sims-val"),
  nLoans: document.getElementById("n-loans-val"),
  rho: document.getElementById("rho-val"),
  lgd: document.getElementById("lgd-val"),
};

const runButton = document.getElementById("run");
const status = document.getElementById("status");
const kpis = document.getElementById("kpis");
const percentiles = document.getElementById("percentiles");
const source = document.getElementById("source");
const canvas = document.getElementById("chart");

function syncReadouts() {
  readouts.nSims.textContent = Number(fields.nSims.value).toLocaleString();
  readouts.nLoans.textContent = Number(fields.nLoans.value).toLocaleString();
  readouts.rho.textContent = Number(fields.rho.value).toFixed(2);
  readouts.lgd.textContent = `${Math.round(Number(fields.lgd.value) * 100)}%`;
}

Object.values(fields).forEach((input) => {
  input.addEventListener("input", syncReadouts);
});

function kpi(label, value) {
  return `<article class="kpi"><p>${label}</p><strong>${value}</strong></article>`;
}

function renderSummary(data) {
  source.textContent = data.source;
  kpis.innerHTML = [
    kpi("Exposure", money.format(data.exposure)),
    kpi("Mean probability of default", `${(data.mean_pd * 100).toFixed(1)}%`),
    kpi("Expected loss", money.format(data.expected_loss)),
    kpi("99% value at risk", money.format(data.var_99)),
    kpi("99% expected shortfall", money.format(data.es_99)),
    kpi("Tail capital (VaR − EL)", money.format(data.tail_capital)),
  ].join("");

  percentiles.innerHTML = Object.entries(data.percentiles)
    .map(([level, value]) => `<div><span>${level}%</span><strong>${money.format(value)}</strong></div>`)
    .join("");

  const gap = data.simulated_mean - data.expected_loss;
  const gapPct = (gap / data.expected_loss) * 100;
  status.textContent =
    `Mean path loss ${money.format(data.simulated_mean)} ` +
    `(${gapPct >= 0 ? "+" : ""}${gapPct.toFixed(1)}% versus the closed-form expected loss). ` +
    `About ${data.mean_defaults.toFixed(0)} defaults per path. ` +
    `99% VaR is ${(data.loss_rate_var99 * 100).toFixed(1)}% of exposure.`;
}

function drawChart(data) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 960;
  const height = 340;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const counts = data.histogram.counts;
  const edges = data.histogram.edges;
  const pad = { top: 16, right: 12, bottom: 32, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const maxCount = Math.max(...counts, 1);
  const maxLoss = edges[edges.length - 1];
  const barW = plotW / counts.length;

  ctx.strokeStyle = "rgba(140, 180, 255, 0.18)";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = "#93a6c9";
  for (let tick = 0; tick <= 4; tick += 1) {
    const y = pad.top + (plotH * tick) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
  }
  for (let tick = 0; tick <= 4; tick += 1) {
    const loss = (maxLoss * tick) / 4;
    const x = pad.left + (plotW * tick) / 4;
    ctx.fillText(compact(loss), x - 16, height - 10);
  }

  counts.forEach((count, i) => {
    const mid = (edges[i] + edges[i + 1]) / 2;
    const inTail = mid >= data.var_99;
    const h = (count / maxCount) * plotH;
    const x = pad.left + i * barW;
    const y = pad.top + plotH - h;
    const gradient = ctx.createLinearGradient(0, y, 0, y + h);
    if (inTail) {
      gradient.addColorStop(0, "rgba(170, 230, 255, 0.95)");
      gradient.addColorStop(1, "rgba(60, 140, 255, 0.35)");
    } else {
      gradient.addColorStop(0, "rgba(130, 185, 255, 0.95)");
      gradient.addColorStop(1, "rgba(30, 80, 200, 0.25)");
    }
    ctx.fillStyle = gradient;
    ctx.fillRect(x + 1, y, Math.max(barW - 2, 1), h);
  });

  marker(ctx, data.expected_loss, maxLoss, pad, plotW, plotH, "#e7f1ff");
  marker(ctx, data.var_99, maxLoss, pad, plotW, plotH, "#7ee0ff");
}

function marker(ctx, value, maxLoss, pad, plotW, plotH, color) {
  if (value > maxLoss) return;
  const x = pad.left + (value / maxLoss) * plotW;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(x, pad.top);
  ctx.lineTo(x, pad.top + plotH);
  ctx.stroke();
}

function compact(value) {
  if (value >= 1_000_000) return `$${(value / 1_000_000).toFixed(1)}m`;
  if (value >= 1_000) return `$${Math.round(value / 1000)}k`;
  return `$${Math.round(value)}`;
}

let controller = null;

async function run() {
  if (controller) controller.abort();
  controller = new AbortController();
  runButton.disabled = true;
  status.textContent = "Simulating paths…";
  try {
    const response = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        n_sims: Number(fields.nSims.value),
        n_loans: Number(fields.nLoans.value),
        rho: Number(fields.rho.value),
        lgd_mean: Number(fields.lgd.value),
        seed: 42,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Simulation failed");
    renderSummary(data);
    drawChart(data);
    canvas._last = data;
  } catch (error) {
    if (error.name !== "AbortError") status.textContent = error.message;
  } finally {
    runButton.disabled = false;
  }
}

runButton.addEventListener("click", run);
window.addEventListener("resize", () => {
  if (canvas._last) drawChart(canvas._last);
});

syncReadouts();
run();
