let GLOBAL_STATE = {};
let pollTimer = null;

const VIEW_TITLES = {
  resumen: ["Resumen Ejecutivo", "Sistema Inteligente de Distribución · Arquitectura Modular en Python + Flask"],
  datos: ["Actividad 1 · Generación de Datos", "Simulación sintética de envíos y análisis exploratorio (EDA)"],
  rf: ["Actividad 2 · Random Forest", "Aprendizaje supervisado para predicción de retrasos logísticos"],
  kmeans: ["Actividad 3 · K-Means & PCA", "Aprendizaje no supervisado y segmentación operativa en 3 clusters"],
  cnn: ["Actividad 4 · Red Neuronal Convolucional", "Deep Learning con PyTorch sobre MNIST + Laboratorio de reconocimiento"],
  verificacion: ["Actividad 5 · Verificación e Integridad", "Comprobación de asserts obligatorios y auditoría de artefactos"],
  simulador: ["Simulador Integral de Envíos", "Inferencia en tiempo real combinando Random Forest, K-Means y fórmula de riesgo"],
};

/* =====================================================================
   GLOBOS DE TEXTO (TOOLTIPS) AL HACER HOVER EN BOTONES ?
   ===================================================================== */
function initHelpTooltips() {
  const tip = document.getElementById("global-tooltip");
  const titleEl = document.getElementById("tooltip-title");
  const bodyEl = document.getElementById("tooltip-body");
  const arrow = tip.querySelector(".speech-tooltip-arrow");

  const show = (btn) => {
    titleEl.textContent = btn.dataset.tipTitle || "Explicación";
    bodyEl.textContent = btn.dataset.tipBody || "";
    tip.classList.add("visible");
    tip.setAttribute("aria-hidden", "false");

    const rect = btn.getBoundingClientRect();
    const tipRect = tip.getBoundingClientRect();
    const margin = 12;

    let top = rect.top - tipRect.height - 12;
    let placeBelow = false;
    if (top < margin) {
      top = rect.bottom + 12;
      placeBelow = true;
    }

    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(margin, Math.min(window.innerWidth - tipRect.width - margin, left));

    tip.style.top = `${top}px`;
    tip.style.left = `${left}px`;

    const arrowLeft = Math.max(16, Math.min(tipRect.width - 26, rect.left + rect.width / 2 - left - 5));
    arrow.style.left = `${arrowLeft}px`;
    if (placeBelow) {
      arrow.style.top = "-5px";
      arrow.style.bottom = "auto";
    } else {
      arrow.style.bottom = "-5px";
      arrow.style.top = "auto";
    }
  };

  const hide = () => {
    tip.classList.remove("visible");
    tip.setAttribute("aria-hidden", "true");
  };

  document.addEventListener("mouseover", (e) => {
    const btn = e.target.closest(".help-btn");
    if (btn) show(btn);
  });
  document.addEventListener("mouseout", (e) => {
    if (e.target.closest(".help-btn")) hide();
  });
  document.addEventListener("focusin", (e) => {
    const btn = e.target.closest(".help-btn");
    if (btn) show(btn);
  });
  document.addEventListener("focusout", (e) => {
    if (e.target.closest(".help-btn")) hide();
  });
}

/* =====================================================================
   NAVEGACION ENTRE VISTAS
   ===================================================================== */
function switchView(viewId) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewId);
  });
  document.querySelectorAll(".view-section").forEach((s) => {
    s.classList.toggle("active", s.id === `view-${viewId}`);
  });
  const [title, sub] = VIEW_TITLES[viewId] || VIEW_TITLES.resumen;
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  if (viewId === "simulador") {
    ejecutarSimulador();
  }
}

/* =====================================================================
   RENDERIZADO DE TODAS LAS SECCIONES DEL DASHBOARD
   ===================================================================== */
function renderDashboard(estado) {
  GLOBAL_STATE = estado || {};
  const { datos, random_forest: rf, kmeans, cnn, verificacion, meta } = GLOBAL_STATE;

  // Status dots
  document.getElementById("dot-resumen")?.classList.toggle("ok", Boolean(datos));
  document.getElementById("dot-datos")?.classList.toggle("ok", Boolean(datos));
  document.getElementById("dot-rf")?.classList.toggle("ok", Boolean(rf));
  document.getElementById("dot-kmeans")?.classList.toggle("ok", Boolean(kmeans));
  document.getElementById("dot-cnn")?.classList.toggle("ok", Boolean(cnn && cnn.ejecutado));
  document.getElementById("dot-verificacion")?.classList.toggle("ok", Boolean(verificacion && verificacion.todas_ok));

  if (meta) {
    document.getElementById("meta-ultima-text").textContent =
      `Última ejecución: ${meta.ultima_ejecucion} (${meta.tiempo_total_seg}s)`;
  }

  // --- RESUMEN ---
  if (datos) {
    document.getElementById("kpi-total").textContent = datos.total_registros.toLocaleString("es-MX");
    document.getElementById("kpi-total-sub").textContent =
      `Retraso: ${datos.porcentaje_retraso}% · A tiempo: ${datos.porcentaje_a_tiempo}%`;
    renderResumenBalance(datos);
    renderDatosView(datos);
  }

  if (rf) {
    document.getElementById("kpi-rf-acc").textContent =
      `${(rf.metricas.accuracy * 100).toFixed(2)}%`;
    document.getElementById("kpi-rf-sub").textContent =
      `F1: ${(rf.metricas.f1 * 100).toFixed(2)}% · ROC-AUC: ${rf.metricas.roc_auc}`;
    renderRfView(rf);
  }

  if (kmeans) {
    const varTotal = (kmeans.pca_varianza[0] + kmeans.pca_varianza[1]).toFixed(1);
    document.getElementById("kpi-km-sub").textContent = `Varianza PCA 2D: ${varTotal}%`;
    renderResumenClusters(kmeans);
    renderKmeansView(kmeans);
  }

  if (cnn && cnn.ejecutado) {
    document.getElementById("kpi-cnn-acc").textContent = `${cnn.accuracy}%`;
    document.getElementById("kpi-cnn-sub").textContent =
      `${cnn.epocas} épocas · ${cnn.dispositivo_nombre}`;
    renderCnnView(cnn);
  } else {
    document.getElementById("kpi-cnn-acc").textContent = "Omitida";
    document.getElementById("kpi-cnn-sub").textContent = "Activa 'Entrenar CNN' para ejecutar";
  }

  if (verificacion) {
    renderVerificacionView(verificacion);
  }
}

function renderDatosView(datos) {
  renderSigmoide(datos);
  const sel = document.getElementById("select-eda-var");
  renderEdaHistograma(datos, sel ? sel.value : "distancia_km");

  // Heatmap correlacion
  const hm = document.getElementById("corr-heatmap");
  if (hm && datos.correlacion) {
    const cols = datos.correlacion.columns;
    const mat = datos.correlacion.matrix;
    hm.style.gridTemplateColumns = `95px repeat(${cols.length}, 1fr)`;
    hm.innerHTML = `<div class="hm-head"></div>` +
      cols.map((c) => `<div class="hm-head">${c.replace("_", " ")}</div>`).join("");

    mat.forEach((row, r) => {
      hm.innerHTML += `<div class="hm-head" style="text-align:right;padding-right:6px;">${cols[r].replace("_", " ")}</div>`;
      row.forEach((v) => {
        const intensity = Math.min(1, Math.abs(v));
        const bg = v >= 0
          ? `rgba(79, 70, 229, ${(0.08 + intensity * 0.78).toFixed(2)})`
          : `rgba(239, 68, 68, ${(0.08 + intensity * 0.78).toFixed(2)})`;
        const fg = intensity > 0.45 ? "#ffffff" : "#0f172a";
        hm.innerHTML += `<div class="hm-cell" style="background:${bg};color:${fg}">${v.toFixed(2)}</div>`;
      });
    });
  }

  // Tabla describe()
  const tbDesc = document.querySelector("#tabla-describe tbody");
  if (tbDesc) {
    tbDesc.innerHTML = Object.entries(datos.estadisticas).map(([k, s]) => `
      <tr>
        <td><strong>${k}</strong></td>
        <td class="mono">${s.mean}</td>
        <td class="mono">${s.std}</td>
        <td class="mono">${s.min}</td>
        <td class="mono">${s.q50}</td>
        <td class="mono">${s.max}</td>
      </tr>
    `).join("");
  }

  // Tabla muestra head()
  const tbMuestra = document.querySelector("#tabla-muestra tbody");
  if (tbMuestra) {
    tbMuestra.innerHTML = datos.muestra.map((r, i) => `
      <tr>
        <td class="mono">${i + 1}</td>
        <td class="mono">${r.distancia_km}</td>
        <td class="mono">${r.peso_kg}</td>
        <td class="mono">${r.trafico}</td>
        <td class="mono">${r.preparacion_horas}</td>
        <td class="mono">${r.paquetes}</td>
        <td>${r.retraso === 1
          ? '<span class="tag-delay">Retrasado (1)</span>'
          : '<span class="tag-ok">A tiempo (0)</span>'}</td>
      </tr>
    `).join("");
  }
}

function renderRfView(rf) {
  document.getElementById("rf-acc").textContent = `${(rf.metricas.accuracy * 100).toFixed(2)}%`;
  document.getElementById("rf-prec").textContent = `${(rf.metricas.precision * 100).toFixed(2)}%`;
  document.getElementById("rf-rec").textContent = `${(rf.metricas.recall * 100).toFixed(2)}%`;
  document.getElementById("rf-f1").textContent = `${(rf.metricas.f1 * 100).toFixed(2)}%`;
  document.getElementById("rf-auc").textContent = rf.metricas.roc_auc.toFixed(4);

  const cm = rf.matriz_confusion;
  const cmGrid = document.getElementById("rf-confusion-grid");
  if (cmGrid) {
    cmGrid.innerHTML = `
      <div></div>
      <div class="cm-axis">Pred: A tiempo (0)</div>
      <div class="cm-axis">Pred: Retrasado (1)</div>
      <div class="cm-axis">Real: A tiempo (0)</div>
      <div class="cm-box good"><div class="cm-val">${cm.tn.toLocaleString("es-MX")}</div><div class="cm-lbl">Verdaderos Negativos (VN)</div></div>
      <div class="cm-box warn"><div class="cm-val">${cm.fp.toLocaleString("es-MX")}</div><div class="cm-lbl">Falsos Positivos (FP)</div></div>
      <div class="cm-axis">Real: Retrasado (1)</div>
      <div class="cm-box bad"><div class="cm-val">${cm.fn.toLocaleString("es-MX")}</div><div class="cm-lbl">Falsos Negativos (FN)</div></div>
      <div class="cm-box good"><div class="cm-val">${cm.tp.toLocaleString("es-MX")}</div><div class="cm-lbl">Verdaderos Positivos (VP)</div></div>
    `;
  }

  renderRfTreeSvg(rf.arbol_muestra);
  renderRfImportancia(rf);
  renderRfRoc(rf);
  renderRfProbs(rf);
}

function renderKmeansView(kmeans) {
  const cards = document.getElementById("kmeans-profile-cards");
  if (cards) {
    cards.innerHTML = kmeans.perfiles.map((p) => `
      <div class="cluster-card" style="border-top-color:${p.color}">
        <div class="cluster-card-top">
          <strong style="font-size:15px;">Cluster ${p.cluster}</strong>
          <span class="pill-neutral">${p.porcentaje_total}% envíos</span>
        </div>
        <div style="font-size:12.5px;font-weight:700;color:${p.color};margin-bottom:4px;">${p.nombre}</div>
        <div style="font-size:12px;color:#64748b;">Total: <strong>${p.cantidad.toLocaleString("es-MX")}</strong> envíos</div>
        <div class="cluster-stats">
          <div class="cluster-stat"><span>% Retrasos</span><strong style="color:${p.color}">${p.porcentaje_retrasos}%</strong></div>
          <div class="cluster-stat"><span>Distancia prom.</span><strong>${p.distancia_km} km</strong></div>
          <div class="cluster-stat"><span>Preparación</span><strong>${p.preparacion_horas} h</strong></div>
          <div class="cluster-stat"><span>Tráfico / Paq.</span><strong>${p.trafico} / ${p.paquetes}</strong></div>
        </div>
      </div>
    `).join("");
  }

  const mode = document.getElementById("km-axis-mode")?.value || "dist_peso";
  renderKmScatter(kmeans, mode);
  renderKmRadar(kmeans);
  renderKmElbow(kmeans);
}

function renderCnnView(cnn) {
  // Diagrama de arquitectura
  const arch = document.getElementById("cnn-arch-diagram");
  if (arch && cnn.arquitectura) {
    arch.innerHTML = cnn.arquitectura.map((layer, i) => `
      <div class="cnn-layer-card">
        <div class="cnn-layer-name">${layer.capa}</div>
        <div class="cnn-layer-shape">${layer.forma}</div>
        <div class="cnn-layer-desc">${layer.detalle}</div>
      </div>
      ${i < cnn.arquitectura.length - 1 ? '<div class="arch-arrow">→</div>' : ""}
    `).join("");
  }

  renderCnnHistory(cnn);
  renderCnnDigits(cnn);

  // Matriz 10x10
  const cmWrap = document.getElementById("cnn-cm10");
  if (cmWrap && cnn.matriz_confusion_10) {
    const mat = cnn.matriz_confusion_10;
    let html = `<table class="cm10-table"><thead><tr><th>Real \\ Pred</th>` +
      [0,1,2,3,4,5,6,7,8,9].map((d) => `<th>${d}</th>`).join("") + `</tr></thead><tbody>`;
    mat.forEach((row, r) => {
      const rowMax = Math.max(...row, 1);
      html += `<tr><th>${r}</th>`;
      row.forEach((val, c) => {
        const isDiag = r === c;
        const alpha = isDiag ? 0.85 : Math.min(0.7, val / 35);
        const bg = isDiag
          ? `rgba(79, 70, 229, ${alpha})`
          : val > 0 ? `rgba(239, 68, 68, ${alpha})` : "transparent";
        const fg = isDiag || alpha > 0.35 ? "#ffffff" : "#475569";
        html += `<td style="background:${bg};color:${fg};font-weight:${isDiag ? 700 : 500}">${val}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    cmWrap.innerHTML = html;
  }

  // Galeria MNIST y carga inicial del primer digito
  if (cnn.galeria && cnn.galeria.length) {
    DigitLab.renderGallery(cnn.galeria);
    DigitLab.loadMatrix28(cnn.galeria[0].pixeles);
  }
}

function renderVerificacionView(verif) {
  const grid = document.getElementById("verif-asserts-grid");
  if (grid && verif.pruebas) {
    grid.innerHTML = verif.pruebas.map((p) => `
      <div class="assert-card ${p.ok ? "" : "fail"}">
        <div>
          <strong>${p.nombre}</strong>
          <div class="assert-expr">assert ${p.expresion}</div>
          <div class="card-sub">Resultado: ${p.valor_obtenido}</div>
        </div>
        <span class="${p.ok ? "tag-ok" : "tag-delay"}">${p.ok ? "APROBADO" : "FALLÓ"}</span>
      </div>
    `).join("");
  }

  // Refrescar imagenes PNG con timestamp para evitar cache
  const ts = Date.now();
  const imgCm = document.getElementById("img-oficial-cm");
  const imgKm = document.getElementById("img-oficial-km");
  const imgCnn = document.getElementById("img-oficial-cnn");
  if (imgCm) imgCm.src = `/resultados/matriz_confusion.png?t=${ts}`;
  if (imgKm) imgKm.src = `/resultados/segmentacion_kmeans.png?t=${ts}`;
  if (imgCnn) imgCnn.src = `/resultados/prediccion_cnn.png?t=${ts}`;

  const tb = document.querySelector("#tabla-artefactos tbody");
  if (tb && verif.artefactos) {
    tb.innerHTML = verif.artefactos.map((a) => `
      <tr>
        <td class="mono"><strong>${a.ruta_relativa}</strong></td>
        <td>${a.descripcion}</td>
        <td>${a.existe ? '<span class="tag-ok">Generado</span>' : '<span class="tag-delay">Pendiente</span>'}</td>
        <td class="mono">${a.existe ? (a.tamano_kb > 1024 ? (a.tamano_kb/1024).toFixed(2) + " MB" : a.tamano_kb + " KB") : "—"}</td>
        <td class="mono">${a.modificado || "—"}</td>
      </tr>
    `).join("");
  }
}

/* =====================================================================
   SIMULADOR EN VIVO
   ===================================================================== */
async function ejecutarSimulador() {
  const dist = Number(document.getElementById("sim-dist").value);
  const peso = Number(document.getElementById("sim-peso").value);
  const traf = Number(document.getElementById("sim-traf").value);
  const prep = Number(document.getElementById("sim-prep").value);
  const paq = Number(document.getElementById("sim-paq").value);

  document.getElementById("val-dist").textContent = `${dist} km`;
  document.getElementById("val-peso").textContent = `${peso.toFixed(1)} kg`;
  document.getElementById("val-traf").textContent = `${traf}`;
  document.getElementById("val-prep").textContent = `${prep.toFixed(1)} h`;
  document.getElementById("val-paq").textContent = `${paq}`;

  try {
    const resp = await fetch("/api/predecir_envio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        distancia_km: dist,
        peso_kg: peso,
        trafico: traf,
        preparacion_horas: prep,
        paquetes: paq,
      }),
    });
    const res = await resp.json();
    if (!res.ok) return;

    const badge = document.getElementById("sim-verdict");
    badge.textContent = res.etiqueta_rf;
    badge.className = `verdict-badge ${res.prediccion_rf === 1 ? "delay" : "ok"}`;

    document.getElementById("sim-prob-rf").textContent = `${res.probabilidad_rf}%`;
    document.getElementById("sim-prob-teo").textContent = `${res.probabilidad_teorica}%`;

    const pctOk = (res.votos_arboles.a_tiempo / res.votos_arboles.total) * 100;
    const pctDelay = (res.votos_arboles.retraso / res.votos_arboles.total) * 100;
    document.getElementById("sim-votes-ok").style.width = `${pctOk}%`;
    document.getElementById("sim-votes-delay").style.width = `${pctDelay}%`;
    document.getElementById("sim-votes-text").textContent =
      `${res.votos_arboles.a_tiempo} A tiempo · ${res.votos_arboles.retraso} Retrasado`;

    document.getElementById("sim-cluster-swatch").style.background = res.cluster.color;
    document.getElementById("sim-cluster-name").textContent =
      `Cluster ${res.cluster.id} — ${res.cluster.nombre}`;
    document.getElementById("sim-cluster-sub").textContent =
      `Tasa histórica de retrasos en este segmento: ${res.cluster.porcentaje_retrasos}%`;

    renderSimContrib(res.contribuciones);
  } catch (e) {
    console.error("Error simulador:", e);
  }
}

/* =====================================================================
   EJECUCION DEL PIPELINE Y POLLING DE PROGRESO
   ===================================================================== */
async function cargarEstadoInicial() {
  const resp = await fetch("/api/estado");
  const data = await resp.json();
  if (data.estado && Object.keys(data.estado).length) {
    renderDashboard(data.estado);
  }
  actualizarProgresoUI(data.progreso);
  if (data.progreso.en_ejecucion) {
    iniciarPolling();
  }
}

function actualizarProgresoUI(prog) {
  const banner = document.getElementById("progress-banner");
  const btn = document.getElementById("btn-ejecutar");
  const logsEl = document.getElementById("console-logs");

  if (prog.logs && prog.logs.length) {
    logsEl.textContent = prog.logs.join("\n");
    logsEl.scrollTop = logsEl.scrollHeight;
  }

  if (prog.en_ejecucion) {
    banner.classList.remove("hidden");
    btn.disabled = true;
    document.getElementById("progress-stage-text").textContent = prog.etapa_actual;
    document.getElementById("progress-pct").textContent = `${prog.progreso}%`;
    document.getElementById("progress-fill").style.width = `${prog.progreso}%`;
  } else {
    banner.classList.add("hidden");
    btn.disabled = false;
  }
}

function iniciarPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    const resp = await fetch("/api/progreso");
    const prog = await resp.json();
    actualizarProgresoUI(prog);
    if (!prog.en_ejecucion) {
      clearInterval(pollTimer);
      pollTimer = null;
      const stResp = await fetch("/api/estado");
      const stData = await stResp.json();
      renderDashboard(stData.estado);
    }
  }, 1200);
}

/* =====================================================================
   INICIALIZACION
   ===================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  initHelpTooltips();
  KMeansSim.init();
  DigitLab.init();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.querySelectorAll(".arch-node[data-jump]").forEach((node) => {
    node.addEventListener("click", () => switchView(node.dataset.jump));
  });

  document.getElementById("select-eda-var")?.addEventListener("change", (e) => {
    renderEdaHistograma(GLOBAL_STATE.datos, e.target.value);
  });

  document.getElementById("km-axis-mode")?.addEventListener("change", (e) => {
    renderKmScatter(GLOBAL_STATE.kmeans, e.target.value);
  });

  // Toggles 2D / 3D para graficas interactivas
  document.querySelectorAll(".dim-toggle").forEach((group) => {
    const target = group.dataset.toggleGroup;
    group.querySelectorAll(".dim-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dim = btn.dataset.dim;
        group.querySelectorAll(".dim-btn").forEach((b) => b.classList.toggle("active", b === btn));

        const el2d = document.getElementById(target === "cnn" ? "cnn-cm10" : `wrap-${target}-2d`);
        const el3d = document.getElementById(`wrap-${target}-3d`);
        if (!el2d || !el3d) return;

        const is3d = dim === "3d";
        el2d.classList.toggle("hidden", is3d);
        el3d.classList.toggle("hidden", !is3d);

        if (is3d) {
          if (target === "eda") renderEda3D();
          if (target === "rf") renderRf3D();
          if (target === "kmeans") renderKm3D(GLOBAL_STATE.kmeans);
          if (target === "cnn") renderCnn3D(GLOBAL_STATE.cnn);
        }
      });
    });
  });

  document.getElementById("btn-animar-rf")?.addEventListener("click", () => {
    if (GLOBAL_STATE.random_forest) {
      animarFlujoRf(GLOBAL_STATE.random_forest.arbol_muestra);
    }
  });

  document.getElementById("btn-toggle-logs")?.addEventListener("click", () => {
    document.getElementById("console-drawer").classList.toggle("hidden");
  });
  document.getElementById("btn-close-logs")?.addEventListener("click", () => {
    document.getElementById("console-drawer").classList.add("hidden");
  });

  document.getElementById("btn-ejecutar")?.addEventListener("click", async () => {
    const total_envios = Number(document.getElementById("cfg-envios").value);
    const epocas_cnn = Number(document.getElementById("cfg-epocas").value);
    const ejecutar_cnn = document.getElementById("cfg-cnn").checked;

    const resp = await fetch("/api/ejecutar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ total_envios, epocas_cnn, ejecutar_cnn }),
    });
    if (resp.ok) {
      document.getElementById("console-drawer").classList.remove("hidden");
      iniciarPolling();
    }
  });

  // Sliders simulador con debounce suave
  let simDebounce = null;
  ["sim-dist", "sim-peso", "sim-traf", "sim-prep", "sim-paq"].forEach((id) => {
    document.getElementById(id)?.addEventListener("input", () => {
      clearTimeout(simDebounce);
      simDebounce = setTimeout(ejecutarSimulador, 90);
    });
  });

  const presets = {
    bajo: { dist: 120, peso: 5, traf: 2, prep: 1.0, paq: 2 },
    medio: { dist: 650, peso: 18, traf: 6, prep: 4.5, paq: 7 },
    alto: { dist: 1380, peso: 36, traf: 9, prep: 10.5, paq: 18 },
  };
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      if (!p) return;
      document.getElementById("sim-dist").value = p.dist;
      document.getElementById("sim-peso").value = p.peso;
      document.getElementById("sim-traf").value = p.traf;
      document.getElementById("sim-prep").value = p.prep;
      document.getElementById("sim-paq").value = p.paq;
      ejecutarSimulador();
    });
  });

  cargarEstadoInicial();
});

/* =====================================================================
   MODAL DE VISUALIZACION PARA TODAS LAS GRAFICAS
   ===================================================================== */
function createModalExpandButton() {
  const btn = document.createElement("button");
  btn.className = "chart-expand-btn";
  btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M16 3h3a2 2 0 0 1 2 2v3"/><path d="M8 21H5a2 2 0 0 1-2-2v-3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/></svg>';
  btn.title = "Ampliar gráfica";
  btn.dataset.tipTitle = "Ampliar gráfica en grande";
  btn.dataset.tipBody = "Abre un visor modal más grande y puedes alternar entre vista 2D y 3D si está disponible.";
  return btn;
}

const MODAL_DOM_SOURCES = [
  { id: "corr-heatmap", has3d: false },
  { id: "rf-confusion-grid", has3d: false },
  { id: "cnn-cm10", has3d: true },
];

function deepClonePreserveFns(obj, seen = new Map()) {
  if (obj === null || typeof obj !== "object") return obj;
  if (typeof obj === "function") return obj;
  if (seen.has(obj)) return seen.get(obj);

  const clone = Array.isArray(obj) ? [] : {};
  seen.set(obj, clone);
  for (const key of Object.keys(obj)) {
    try {
      clone[key] = deepClonePreserveFns(obj[key], seen);
    } catch (_) {
      clone[key] = obj[key];
    }
  }
  return clone;
}

function attachExpandToCard(card) {
  const wrap = card.querySelector(".chart-wrap");
  const domSourceEl = MODAL_DOM_SOURCES
    .map((s) => ({ el: card.querySelector(`#${s.id}`), cfg: s }))
    .find((x) => x.el);
  if (!wrap && !domSourceEl) return;

  const header = card.querySelector(".card-header");
  if (!header || header.querySelector(".chart-expand-btn")) return;

  const actions = header.querySelector(".header-actions") || header;
  const btn = createModalExpandButton();
  actions.appendChild(btn);

  btn.addEventListener("click", () => {
    const modal = document.getElementById("chart-modal");
    const modalCanvas = document.getElementById("modal-2d-canvas");
    const modalDom = document.getElementById("modal-2d-dom");
    const modal3d = document.getElementById("modal-3d-wrap");
    const modalTitle = document.getElementById("modal-chart-title");
    const dimToggle = document.getElementById("modal-dim-toggle");
    const dim2d = dimToggle.querySelector('[data-dim="2d"]');
    const dim3d = dimToggle.querySelector('[data-dim="3d"]');

    const titleText = (card.querySelector("h3") || card.querySelector("h2") || document.createElement("div")).textContent.trim();
    modalTitle.textContent = titleText || "Visualización de gráfica";

    modal.classList.remove("hidden");
    document.body.style.overflow = "hidden";

    const canvas = wrap ? wrap.querySelector("canvas") : null;
    const sourceConfig = canvas && canvas.id && ChartConfigs[canvas.id]
      ? ChartConfigs[canvas.id]
      : (canvas && Chart.getChart(canvas) ? Chart.getChart(canvas).config : null);

    if (sourceConfig) {
      modalDom.classList.add("hidden");
      modalDom.innerHTML = "";
      modalCanvas.classList.remove("hidden");

      const cfg = deepClonePreserveFns(sourceConfig);
      cfg.options = cfg.options || {};
      cfg.options.maintainAspectRatio = false;
      cfg.options.responsive = true;
      cfg.options.animation = { duration: 450, easing: "easeOutQuart" };
      cfg.options.plugins = cfg.options.plugins || {};
      cfg.options.plugins.legend = cfg.options.plugins.legend || {};
      cfg.options.plugins.legend.position = "bottom";

      if (modalCanvas._chartInstance) {
        modalCanvas._chartInstance.destroy();
      }
      const ctx = modalCanvas.getContext("2d");
      modalCanvas._chartInstance = new Chart(ctx, cfg);
    } else if (domSourceEl) {
      // Contenido 2D basado en HTML (tablas, heatmaps, confusion grids)
      modalCanvas.classList.add("hidden");
      modalDom.classList.remove("hidden");
      modalDom.innerHTML = "";
      const clone = domSourceEl.el.cloneNode(true);
      clone.removeAttribute("id");
      clone.classList.remove("hidden");
      modalDom.appendChild(clone);
    } else {
      // Grafica aun no renderizada (carga inicial en progreso)
      modalCanvas.classList.add("hidden");
      modalDom.classList.remove("hidden");
      modalDom.innerHTML =
        '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;gap:10px;color:#64748b;font-weight:600;">' +
        '<div class="spinner" style="width:26px;height:26px;"></div>' +
        "<span>La gráfica aún se está generando, inténtalo en unos segundos...</span></div>";
    }

    // Determinar si esta tarjeta soporta vista 3D
    const titleLower = titleText.toLowerCase();
    let render3dFn = null;
    if (titleLower.includes("distribución y tasa de retraso")) render3dFn = () => renderEda3D("modal-3d-wrap");
    else if (titleLower.includes("distribución de probabilidades predichas")) render3dFn = () => renderRf3D("modal-3d-wrap");
    else if (titleLower.includes("dispersión interactiva de envíos")) render3dFn = () => renderKm3D(GLOBAL_STATE.kmeans, "modal-3d-wrap");
    else if (titleLower.includes("confusión 10 × 10")) render3dFn = () => renderCnn3D(GLOBAL_STATE.cnn, "modal-3d-wrap");

    dimToggle.style.display = render3dFn ? "inline-flex" : "none";

    const domHasContent = modalDom.innerHTML.trim() !== "" && !sourceConfig;
    const setModalDim = (dim) => {
      const is3d = dim === "3d" && render3dFn;
      dim2d.classList.toggle("active", !is3d);
      dim3d.classList.toggle("active", is3d);
      if (is3d) {
        modalCanvas.classList.add("hidden");
        modalDom.classList.add("hidden");
        modal3d.classList.remove("hidden");
        render3dFn();
      } else {
        modal3d.classList.add("hidden");
        if (domHasContent) {
          modalDom.classList.remove("hidden");
        } else {
          modalCanvas.classList.remove("hidden");
        }
      }
    };

    dim2d.onclick = () => setModalDim("2d");
    dim3d.onclick = () => setModalDim("3d");

    // Estado inicial del modal
    setModalDim("2d");
  });
}

function initChartModals() {
  document.querySelectorAll(".card").forEach((card) => {
    if (
      card.querySelector(".chart-wrap") ||
      MODAL_DOM_SOURCES.some((s) => card.querySelector(`#${s.id}`))
    ) {
      attachExpandToCard(card);
    }
  });

  const closeModal = () => {
    const modal = document.getElementById("chart-modal");
    const modalCanvas = document.getElementById("modal-2d-canvas");
    const modalDom = document.getElementById("modal-2d-dom");
    const modal3d = document.getElementById("modal-3d-wrap");
    modal.classList.add("hidden");
    document.body.style.overflow = "";
    if (modalCanvas._chartInstance) {
      modalCanvas._chartInstance.destroy();
      modalCanvas._chartInstance = null;
    }
    modalDom.innerHTML = "";
    modalDom.classList.add("hidden");
    modal3d.classList.add("hidden");
    if (typeof Plotly !== "undefined") Plotly.purge(modal3d);
  };

  document.getElementById("modal-close")?.addEventListener("click", closeModal);
  document.getElementById("modal-backdrop")?.addEventListener("click", closeModal);
}

document.addEventListener("DOMContentLoaded", () => {
  initChartModals();
});
