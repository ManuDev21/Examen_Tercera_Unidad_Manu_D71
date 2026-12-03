/* Registro global de graficas Chart.js para destruccion limpia y animaciones */
const ChartsRegistry = {};
const ChartConfigs = {};

Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
Chart.defaults.color = "#475569";

function createOrReplaceChart(id, config) {
  const canvas = document.getElementById(id);
  if (!canvas) return null;
  if (ChartsRegistry[id]) {
    ChartsRegistry[id].destroy();
  }
  ChartConfigs[id] = config;
  config.options = config.options || {};
  config.options.responsive = true;
  config.options.maintainAspectRatio = false;
  config.options.animation = config.options.animation || {
    duration: 750,
    easing: "easeOutQuart",
  };
  ChartsRegistry[id] = new Chart(canvas.getContext("2d"), config);
  return ChartsRegistry[id];
}

const LABELS_VAR = {
  distancia_km: "Distancia (km)",
  peso_kg: "Peso (kg)",
  trafico: "Tráfico (1-10)",
  preparacion_horas: "Preparación (h)",
  paquetes: "Paquetes",
};

function renderResumenBalance(datos) {
  if (!datos) return;
  createOrReplaceChart("chart-resumen-balance", {
    type: "doughnut",
    data: {
      labels: ["A tiempo (0)", "Retrasado (1)"],
      datasets: [{
        data: [datos.a_tiempo, datos.retrasados],
        backgroundColor: ["#10b981", "#ef4444"],
        borderWidth: 3,
        borderColor: "#ffffff",
        hoverOffset: 8,
      }],
    },
    options: {
      cutout: "66%",
      plugins: {
        legend: { position: "bottom", labels: { padding: 16, usePointStyle: true } },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const pct = ((ctx.parsed / datos.total_registros) * 100).toFixed(2);
              return ` ${ctx.label}: ${ctx.parsed.toLocaleString("es-MX")} (${pct}%)`;
            },
          },
        },
      },
    },
  });
}

function renderResumenClusters(kmeans) {
  if (!kmeans || !kmeans.perfiles) return;
  createOrReplaceChart("chart-resumen-clusters", {
    type: "bar",
    data: {
      labels: kmeans.perfiles.map((p) => `Cluster ${p.cluster}`),
      datasets: [{
        label: "% de Retrasos",
        data: kmeans.perfiles.map((p) => p.porcentaje_retrasos),
        backgroundColor: kmeans.perfiles.map((p) => p.color),
        borderRadius: 10,
        maxBarThickness: 56,
      }],
    },
    options: {
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            afterLabel: (ctx) => {
              const p = kmeans.perfiles[ctx.dataIndex];
              return `Perfil: ${p.nombre}\nEnvíos: ${p.cantidad.toLocaleString("es-MX")}`;
            },
          },
        },
      },
      scales: {
        y: { beginAtZero: true, max: 100, ticks: { callback: (v) => v + "%" }, grid: { color: "#f1f5f9" } },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderSigmoide(datos) {
  if (!datos || !datos.curva_sigmoide) return;
  createOrReplaceChart("chart-sigmoide", {
    type: "line",
    data: {
      labels: datos.curva_sigmoide.z,
      datasets: [{
        label: "P(retraso = 1)",
        data: datos.curva_sigmoide.prob.map((p) => +(p * 100).toFixed(2)),
        borderColor: "#4f46e5",
        backgroundColor: "rgba(79, 70, 229, 0.12)",
        fill: true,
        tension: 0.4,
        pointRadius: 0,
        borderWidth: 2.8,
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Puntuación de riesgo (z)" }, grid: { color: "#f1f5f9" } },
        y: { min: 0, max: 100, ticks: { callback: (v) => v + "%" }, grid: { color: "#f1f5f9" } },
      },
    },
  });
}

function renderEdaHistograma(datos, varName) {
  if (!datos || !datos.histogramas || !datos.histogramas[varName]) return;
  const h = datos.histogramas[varName];
  createOrReplaceChart("chart-eda-hist", {
    type: "bar",
    data: {
      labels: h.labels,
      datasets: [
        {
          type: "bar",
          label: "Cantidad de envíos",
          data: h.counts,
          backgroundColor: "rgba(79, 70, 229, 0.25)",
          borderColor: "#4f46e5",
          borderWidth: 1.5,
          borderRadius: 6,
          yAxisID: "y",
        },
        {
          type: "line",
          label: "% de retraso",
          data: h.delay_rate,
          borderColor: "#ef4444",
          backgroundColor: "#ef4444",
          borderWidth: 2.6,
          tension: 0.35,
          pointRadius: 3.5,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "top", labels: { usePointStyle: true } } },
      scales: {
        y: { position: "left", beginAtZero: true, grid: { color: "#f1f5f9" } },
        y1: {
          position: "right",
          min: 0,
          max: 100,
          ticks: { callback: (v) => v + "%" },
          grid: { drawOnChartArea: false },
        },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderRfImportancia(rf) {
  if (!rf || !rf.importancias) return;
  createOrReplaceChart("chart-rf-importancia", {
    type: "bar",
    data: {
      labels: rf.importancias.map((i) => LABELS_VAR[i.variable] || i.variable),
      datasets: [{
        label: "Importancia (%)",
        data: rf.importancias.map((i) => +(i.importancia * 100).toFixed(2)),
        backgroundColor: ["#4f46e5", "#6366f1", "#06b6d4", "#10b981", "#f59e0b"],
        borderRadius: 8,
      }],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, ticks: { callback: (v) => v + "%" }, grid: { color: "#f1f5f9" } },
        y: { grid: { display: false } },
      },
    },
  });
}

function renderRfRoc(rf) {
  if (!rf || !rf.curva_roc) return;
  const pts = rf.curva_roc.fpr.map((x, idx) => ({ x, y: rf.curva_roc.tpr[idx] }));
  createOrReplaceChart("chart-rf-roc", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: `Random Forest (AUC = ${rf.metricas.roc_auc})`,
          data: pts,
          showLine: true,
          borderColor: "#4f46e5",
          backgroundColor: "rgba(79, 70, 229, 0.12)",
          fill: true,
          pointRadius: 0,
          borderWidth: 2.8,
        },
        {
          label: "Azar (AUC = 0.50)",
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          showLine: true,
          borderColor: "#94a3b8",
          borderDash: [6, 6],
          pointRadius: 0,
          borderWidth: 1.5,
        },
      ],
    },
    options: {
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true } } },
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "Tasa de Falsos Positivos (FPR)" }, grid: { color: "#f1f5f9" } },
        y: { min: 0, max: 1, title: { display: true, text: "Tasa de Verdaderos Positivos (TPR)" }, grid: { color: "#f1f5f9" } },
      },
    },
  });
}

function renderRfProbs(rf) {
  if (!rf || !rf.distribucion_probabilidades) return;
  const dp = rf.distribucion_probabilidades;
  createOrReplaceChart("chart-rf-probs", {
    type: "bar",
    data: {
      labels: dp.labels,
      datasets: [
        {
          label: "Real: A tiempo (0)",
          data: dp.a_tiempo,
          backgroundColor: "rgba(16, 185, 129, 0.65)",
          borderRadius: 4,
        },
        {
          label: "Real: Retrasado (1)",
          data: dp.retrasado,
          backgroundColor: "rgba(239, 68, 68, 0.65)",
          borderRadius: 4,
        },
      ],
    },
    options: {
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true } } },
      scales: {
        x: { stacked: false, grid: { display: false }, ticks: { maxRotation: 45, font: { size: 10 } } },
        y: { beginAtZero: true, grid: { color: "#f1f5f9" } },
      },
    },
  });
}

function renderKmScatter(kmeans, mode) {
  if (!kmeans || !kmeans.muestra_puntos) return;
  const axesMap = {
    dist_peso: { x: "distancia_km", y: "peso_kg", xl: "Distancia (km)", yl: "Peso (kg)" },
    pca: { x: "pc1", y: "pc2", xl: `PC1 (${kmeans.pca_varianza[0]}% var)`, yl: `PC2 (${kmeans.pca_varianza[1]}% var)` },
    dist_prep: { x: "distancia_km", y: "preparacion_horas", xl: "Distancia (km)", yl: "Preparación (horas)" },
    traf_paq: { x: "trafico", y: "paquetes", xl: "Tráfico (1-10)", yl: "Paquetes" },
  };
  const cfg = axesMap[mode] || axesMap.dist_peso;

  const datasets = kmeans.perfiles.map((p) => {
    const pts = kmeans.muestra_puntos
      .filter((pt) => pt.cluster === p.cluster)
      .map((pt) => ({ x: pt[cfg.x], y: pt[cfg.y] }));
    return {
      label: `Cluster ${p.cluster} (${p.porcentaje_retrasos}% ret.)`,
      data: pts,
      backgroundColor: p.color + "88",
      pointRadius: 3,
      pointHoverRadius: 5,
    };
  });

  // Agregar centroides visibles
  const centroidPts = kmeans.perfiles.map((p) => {
    if (mode === "pca") {
      return { x: p.centroide_pca.pc1, y: p.centroide_pca.pc2 };
    }
    return { x: p.centroide_orig[cfg.x], y: p.centroide_orig[cfg.y] };
  });
  datasets.push({
    label: "Centroides",
    data: centroidPts,
    backgroundColor: "#0f172a",
    borderColor: "#ffffff",
    borderWidth: 2,
    pointStyle: "star",
    pointRadius: 11,
  });

  createOrReplaceChart("chart-km-scatter", {
    type: "scatter",
    data: { datasets },
    options: {
      animation: { duration: 450 },
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true } } },
      scales: {
        x: { title: { display: true, text: cfg.xl }, grid: { color: "#f1f5f9" } },
        y: { title: { display: true, text: cfg.yl }, grid: { color: "#f1f5f9" } },
      },
    },
  });
}

function renderKmRadar(kmeans) {
  if (!kmeans || !kmeans.perfiles) return;
  createOrReplaceChart("chart-km-radar", {
    type: "radar",
    data: {
      labels: ["Distancia", "Peso", "Tráfico", "Preparación", "Paquetes"],
      datasets: kmeans.perfiles.map((p) => ({
        label: `Cluster ${p.cluster}`,
        data: p.radar,
        borderColor: p.color,
        backgroundColor: p.color + "28",
        borderWidth: 2.4,
        pointBackgroundColor: p.color,
      })),
    },
    options: {
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true } } },
      scales: {
        r: { min: 0, max: 100, ticks: { stepSize: 25, backdropColor: "transparent" } },
      },
    },
  });
}

function renderKmElbow(kmeans) {
  if (!kmeans || !kmeans.codo) return;
  createOrReplaceChart("chart-km-elbow", {
    type: "line",
    data: {
      labels: kmeans.codo.k.map((k) => `k = ${k}`),
      datasets: [{
        label: "Inercia intra-cluster",
        data: kmeans.codo.inercia,
        borderColor: "#f59e0b",
        backgroundColor: "rgba(245, 158, 11, 0.14)",
        fill: true,
        tension: 0.3,
        borderWidth: 2.8,
        pointRadius: kmeans.codo.k.map((k) => (k === 3 ? 8 : 4)),
        pointBackgroundColor: kmeans.codo.k.map((k) => (k === 3 ? "#4f46e5" : "#f59e0b")),
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        y: { grid: { color: "#f1f5f9" } },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderCnnHistory(cnn) {
  if (!cnn || !cnn.historial || !cnn.historial.length) return;
  const labels = cnn.historial.map((h) => `Época ${h.epoca}`);
  createOrReplaceChart("chart-cnn-history", {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Loss Entrenamiento",
          data: cnn.historial.map((h) => h.train_loss),
          borderColor: "#ef4444",
          tension: 0.3,
          borderWidth: 2.4,
          yAxisID: "y",
        },
        {
          label: "Loss Prueba",
          data: cnn.historial.map((h) => h.val_loss),
          borderColor: "#f59e0b",
          borderDash: [5, 4],
          tension: 0.3,
          borderWidth: 2,
          yAxisID: "y",
        },
        {
          label: "Accuracy Prueba (%)",
          data: cnn.historial.map((h) => h.val_acc),
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.12)",
          fill: true,
          tension: 0.3,
          borderWidth: 2.6,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true } } },
      scales: {
        y: { position: "left", title: { display: true, text: "Loss" }, grid: { color: "#f1f5f9" } },
        y1: {
          position: "right",
          min: 90,
          max: 100,
          title: { display: true, text: "Accuracy (%)" },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });
}

function renderCnnDigits(cnn) {
  if (!cnn || !cnn.accuracy_por_digito) return;
  createOrReplaceChart("chart-cnn-digits", {
    type: "bar",
    data: {
      labels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
      datasets: [{
        label: "Precisión (%)",
        data: cnn.accuracy_por_digito,
        backgroundColor: "#4f46e5",
        borderRadius: 7,
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 92, max: 100, ticks: { callback: (v) => v + "%" }, grid: { color: "#f1f5f9" } },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderCnnLiveProbs(probs) {
  if (!probs) return;
  const maxVal = Math.max(...probs);
  createOrReplaceChart("chart-cnn-live-probs", {
    type: "bar",
    data: {
      labels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
      datasets: [{
        label: "Probabilidad (%)",
        data: probs,
        backgroundColor: probs.map((p) => (p === maxVal ? "#4f46e5" : "#cbd5e1")),
        borderRadius: 6,
      }],
    },
    options: {
      animation: { duration: 350 },
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 100, ticks: { callback: (v) => v + "%" }, grid: { color: "#f1f5f9" } },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderSimContrib(contribuciones) {
  if (!contribuciones) return;
  createOrReplaceChart("chart-sim-contrib", {
    type: "bar",
    data: {
      labels: contribuciones.map((c) => c.variable),
      datasets: [{
        label: "Aporte a z",
        data: contribuciones.map((c) => c.valor),
        backgroundColor: contribuciones.map((c) => (c.valor >= 0 ? "#ef4444" : "#10b981")),
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      animation: { duration: 300 },
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#f1f5f9" } },
        y: { grid: { display: false } },
      },
    },
  });
}

/* =====================================================================
   GRAFICAS INTERACTIVAS EN 3D (PLOTLY.JS)
   ===================================================================== */
const PLOTLY_CONFIG = { responsive: true, displaylogo: false };

function renderEda3D(targetId) {
  const el = document.getElementById(targetId || "wrap-eda-3d");
  if (!el || typeof Plotly === "undefined") return;

  const dists = [];
  for (let d = 50; d <= 1500; d += 75) dists.push(d);
  const preps = [];
  for (let p = 0.5; p <= 12; p += 0.6) preps.push(+p.toFixed(1));

  const zMatrix = preps.map((prep) =>
    dists.map((dist) => {
      const z = -3.8 + 0.85 * (dist / 100) + 0.55 * (prep - 2);
      return +((1 / (1 + Math.exp(-z))) * 100).toFixed(2);
    })
  );

  Plotly.react(
    el,
    [{
      type: "surface",
      x: dists,
      y: preps,
      z: zMatrix,
      colorscale: [
        [0, "#10b981"],
        [0.45, "#06b6d4"],
        [0.72, "#f59e0b"],
        [1, "#ef4444"],
      ],
      colorbar: { title: "% Retraso", thickness: 12, len: 0.75 },
    }],
    {
      margin: { l: 0, r: 0, t: 10, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      scene: {
        xaxis: { title: "Distancia (km)" },
        yaxis: { title: "Preparación (h)" },
        zaxis: { title: "Prob. Retraso (%)", range: [0, 100] },
        camera: { eye: { x: 1.55, y: 1.45, z: 1.1 } },
      },
    },
    PLOTLY_CONFIG
  );
}

function renderRf3D(targetId) {
  const el = document.getElementById(targetId || "wrap-rf-3d");
  if (!el || typeof Plotly === "undefined") return;

  const dists = [];
  for (let d = 50; d <= 1500; d += 100) dists.push(d);
  const trafs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

  const zMatrix = trafs.map((traf) =>
    dists.map((dist) => {
      const z = -3.8 + 0.85 * (dist / 100) + 0.32 * (traf - 5) + 0.55 * (4 - 2);
      return +((1 / (1 + Math.exp(-z))) * 100).toFixed(2);
    })
  );

  Plotly.react(
    el,
    [{
      type: "surface",
      x: dists,
      y: trafs,
      z: zMatrix,
      colorscale: "Viridis",
      colorbar: { title: "% Riesgo", thickness: 12, len: 0.75 },
    }],
    {
      margin: { l: 0, r: 0, t: 10, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      scene: {
        xaxis: { title: "Distancia (km)" },
        yaxis: { title: "Tráfico (1-10)" },
        zaxis: { title: "Prob. (%)", range: [0, 100] },
        camera: { eye: { x: 1.5, y: 1.5, z: 1.05 } },
      },
    },
    PLOTLY_CONFIG
  );
}

function renderKm3D(kmeans, targetId) {
  const el = document.getElementById(targetId || "wrap-kmeans-3d");
  if (!el || !kmeans || !kmeans.muestra_puntos || typeof Plotly === "undefined") return;

  const traces = kmeans.perfiles.map((p) => {
    const pts = kmeans.muestra_puntos.filter((pt) => pt.cluster === p.cluster);
    return {
      type: "scatter3d",
      mode: "markers",
      name: `Cluster ${p.cluster} (${p.porcentaje_retrasos}%)`,
      x: pts.map((pt) => pt.distancia_km),
      y: pts.map((pt) => pt.peso_kg),
      z: pts.map((pt) => pt.preparacion_horas),
      marker: { size: 3.4, color: p.color, opacity: 0.72 },
    };
  });

  traces.push({
    type: "scatter3d",
    mode: "markers",
    name: "Centroides",
    x: kmeans.perfiles.map((p) => p.centroide_orig.distancia_km),
    y: kmeans.perfiles.map((p) => p.centroide_orig.peso_kg),
    z: kmeans.perfiles.map((p) => p.centroide_orig.preparacion_horas),
    marker: {
      size: 9,
      symbol: "diamond",
      color: "#0f172a",
      line: { color: "#ffffff", width: 2 },
    },
  });

  Plotly.react(
    el,
    traces,
    {
      margin: { l: 0, r: 0, t: 10, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      legend: { orientation: "h", y: 0.02 },
      scene: {
        xaxis: { title: "Distancia (km)" },
        yaxis: { title: "Peso (kg)" },
        zaxis: { title: "Preparación (h)" },
        camera: { eye: { x: 1.5, y: 1.45, z: 1.1 } },
      },
    },
    PLOTLY_CONFIG
  );
}

function renderCnn3D(cnn, targetId) {
  const el = document.getElementById(targetId || "wrap-cnn-3d");
  if (!el || !cnn || !cnn.matriz_confusion_10 || typeof Plotly === "undefined") return;

  const digits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  Plotly.react(
    el,
    [{
      type: "surface",
      x: digits,
      y: digits,
      z: cnn.matriz_confusion_10,
      colorscale: [
        [0, "#eef2ff"],
        [0.2, "#818cf8"],
        [0.6, "#4f46e5"],
        [1, "#06b6d4"],
      ],
      colorbar: { title: "Imágenes", thickness: 12, len: 0.75 },
    }],
    {
      margin: { l: 0, r: 0, t: 10, b: 0 },
      paper_bgcolor: "rgba(0,0,0,0)",
      scene: {
        xaxis: { title: "Predicho (0-9)", tickvals: digits },
        yaxis: { title: "Real (0-9)", tickvals: digits },
        zaxis: { title: "Cantidad" },
        camera: { eye: { x: 1.6, y: 1.45, z: 1.15 } },
      },
    },
    PLOTLY_CONFIG
  );
}
