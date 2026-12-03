/* =====================================================================
   REPRESENTACIONES VISUALES INTERACTIVAS DE LOS 3 ALGORITMOS
   1. Arbol real de Random Forest (SVG con animacion de recorrido)
   2. Simulador paso a paso de K-Means en Canvas
   3. Laboratorio interactivo de dibujo CNN + Feature Maps Conv1/Conv2
   ===================================================================== */

let rfTreeNodesCache = [];

function renderRfTreeSvg(rootNode) {
  const svg = document.getElementById("svg-rf-tree");
  if (!svg || !rootNode) return;
  svg.innerHTML = "";
  rfTreeNodesCache = [];

  const nodes = [];
  const edges = [];

  function layout(node, depth, xMin, xMax, parentId = null, branchLabel = "") {
    const x = (xMin + xMax) / 2;
    const y = 42 + depth * 92;
    const item = { node, x, y, depth };
    nodes.push(item);
    if (parentId !== null) {
      edges.push({ from: parentId, to: node.id, label: branchLabel });
    }
    if (!node.es_hoja && node.left && node.right) {
      const mid = (xMin + xMax) / 2;
      layout(node.left, depth + 1, xMin, mid, node.id, "Sí (≤)");
      layout(node.right, depth + 1, mid, xMax, node.id, "No (>)");
    }
  }

  layout(rootNode, 0, 20, 940);
  rfTreeNodesCache = nodes;
  const byId = Object.fromEntries(nodes.map((n) => [n.node.id, n]));

  const ns = "http://www.w3.org/2000/svg";

  // Dibujar aristas
  edges.forEach((e) => {
    const a = byId[e.from];
    const b = byId[e.to];
    const path = document.createElementNS(ns, "path");
    const midY = (a.y + b.y) / 2;
    path.setAttribute("d", `M ${a.x} ${a.y + 22} C ${a.x} ${midY}, ${b.x} ${midY}, ${b.x} ${b.y - 22}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#cbd5e1");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("data-edge", `${e.from}-${e.to}`);
    svg.appendChild(path);

    const lbl = document.createElementNS(ns, "text");
    lbl.setAttribute("x", (a.x + b.x) / 2);
    lbl.setAttribute("y", midY - 3);
    lbl.setAttribute("text-anchor", "middle");
    lbl.setAttribute("font-size", "10");
    lbl.setAttribute("font-weight", "700");
    lbl.setAttribute("fill", "#64748b");
    lbl.textContent = e.label;
    svg.appendChild(lbl);
  });

  // Dibujar nodos
  nodes.forEach(({ node, x, y }) => {
    const g = document.createElementNS(ns, "g");
    g.setAttribute("data-node", node.id);

    const w = node.es_hoja ? 104 : 134;
    const h = 44;
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", x - w / 2);
    rect.setAttribute("y", y - h / 2);
    rect.setAttribute("width", w);
    rect.setAttribute("height", h);
    rect.setAttribute("rx", "9");

    if (node.es_hoja) {
      const isDelay = node.pred === "Retrasado";
      rect.setAttribute("fill", isDelay ? "#fef2f2" : "#ecfdf5");
      rect.setAttribute("stroke", isDelay ? "#ef4444" : "#10b981");
    } else {
      rect.setAttribute("fill", "#ffffff");
      rect.setAttribute("stroke", "#4f46e5");
    }
    rect.setAttribute("stroke-width", "1.8");
    g.appendChild(rect);

    const t1 = document.createElementNS(ns, "text");
    t1.setAttribute("x", x);
    t1.setAttribute("y", y - 3);
    t1.setAttribute("text-anchor", "middle");
    t1.setAttribute("font-size", "10.5");
    t1.setAttribute("font-weight", "700");
    t1.setAttribute("fill", "#0f172a");
    t1.textContent = node.es_hoja
      ? node.pred
      : `${node.feature.replace("_", " ")} ≤ ${node.threshold}`;
    g.appendChild(t1);

    const t2 = document.createElementNS(ns, "text");
    t2.setAttribute("x", x);
    t2.setAttribute("y", y + 12);
    t2.setAttribute("text-anchor", "middle");
    t2.setAttribute("font-size", "9.5");
    t2.setAttribute("fill", "#64748b");
    t2.textContent = `P(ret): ${node.prob_retraso}% · n=${node.samples.toLocaleString("es-MX")}`;
    g.appendChild(t2);

    svg.appendChild(g);
  });
}

function animarFlujoRf(rootNode) {
  const svg = document.getElementById("svg-rf-tree");
  if (!svg || !rootNode) return;

  // Reset estilos
  svg.querySelectorAll("path").forEach((p) => {
    p.setAttribute("stroke", "#cbd5e1");
    p.setAttribute("stroke-width", "2");
  });
  svg.querySelectorAll("rect").forEach((r) => r.setAttribute("stroke-width", "1.8"));

  // Construir camino aleatorio desde la raiz hasta una hoja
  const camino = [rootNode];
  let curr = rootNode;
  while (!curr.es_hoja && curr.left && curr.right) {
    curr = Math.random() < 0.5 ? curr.left : curr.right;
    camino.push(curr);
  }

  camino.forEach((nodo, idx) => {
    setTimeout(() => {
      const g = svg.querySelector(`g[data-node="${nodo.id}"] rect`);
      if (g) {
        g.setAttribute("stroke", "#4f46e5");
        g.setAttribute("stroke-width", "3.5");
      }
      if (idx > 0) {
        const prev = camino[idx - 1];
        const edge = svg.querySelector(`path[data-edge="${prev.id}-${nodo.id}"]`);
        if (edge) {
          edge.setAttribute("stroke", "#4f46e5");
          edge.setAttribute("stroke-width", "3.5");
        }
      }
    }, idx * 420);
  });
}

/* =====================================================================
   SIMULADOR ANIMADO DE K-MEANS
   ===================================================================== */
const KMeansSim = {
  canvas: null,
  ctx: null,
  points: [],
  centroids: [],
  trails: [[], [], []],
  colors: ["#10b981", "#f59e0b", "#ef4444"],
  phase: "assign",
  iter: 0,
  timer: null,
  converged: false,

  init() {
    this.canvas = document.getElementById("canvas-kmeans-sim");
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext("2d");
    this.reset();

    document.getElementById("btn-km-step")?.addEventListener("click", () => this.step());
    document.getElementById("btn-km-reset")?.addEventListener("click", () => this.reset());
    document.getElementById("btn-km-play")?.addEventListener("click", () => this.togglePlay());
  },

  reset() {
    this.stop();
    this.iter = 0;
    this.phase = "assign";
    this.converged = false;
    this.points = [];
    this.trails = [[], [], []];

    const centers = [
      { x: 190, y: 215 },
      { x: 460, y: 110 },
      { x: 720, y: 190 },
    ];
    centers.forEach((c) => {
      for (let i = 0; i < 45; i++) {
        const angle = Math.random() * Math.PI * 2;
        const radius = (Math.random() + Math.random()) * 58;
        this.points.push({
          x: Math.max(30, Math.min(870, c.x + Math.cos(angle) * radius * 1.3)),
          y: Math.max(25, Math.min(275, c.y + Math.sin(angle) * radius * 0.85)),
          cluster: -1,
        });
      }
    });

    // Inicializar 3 centroides en posiciones aleatorias
    this.centroids = [0, 1, 2].map(() => ({
      x: 120 + Math.random() * 660,
      y: 45 + Math.random() * 210,
    }));
    this.centroids.forEach((c, i) => this.trails[i].push({ x: c.x, y: c.y }));

    this.updateStatus("Centroides inicializados aleatoriamente. Pulsa 'Siguiente Paso' o 'Reproducir'.");
    this.draw();
  },

  step() {
    if (this.converged) {
      this.stop();
      return;
    }
    if (this.phase === "assign") {
      this.iter++;
      this.points.forEach((p) => {
        let best = 0;
        let bestD = Infinity;
        this.centroids.forEach((c, idx) => {
          const d = (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
          if (d < bestD) {
            bestD = d;
            best = idx;
          }
        });
        p.cluster = best;
      });
      this.phase = "update";
      this.updateStatus(`Iteración ${this.iter} — Paso 1: Cada envío fue asignado a su centroide más cercano.`);
    } else {
      let maxMove = 0;
      this.centroids.forEach((c, idx) => {
        const grp = this.points.filter((p) => p.cluster === idx);
        if (grp.length) {
          const nx = grp.reduce((s, p) => s + p.x, 0) / grp.length;
          const ny = grp.reduce((s, p) => s + p.y, 0) / grp.length;
          maxMove = Math.max(maxMove, Math.hypot(nx - c.x, ny - c.y));
          c.x = nx;
          c.y = ny;
          this.trails[idx].push({ x: nx, y: ny });
        }
      });
      this.phase = "assign";
      if (maxMove < 0.8) {
        this.converged = true;
        this.stop();
        this.updateStatus(`¡Convergencia alcanzada en ${this.iter} iteraciones! Los centroides se estabilizaron.`);
      } else {
        this.updateStatus(`Iteración ${this.iter} — Paso 2: Centroides recalculados al promedio de cada cluster.`);
      }
    }
    this.draw();
  },

  togglePlay() {
    const btn = document.getElementById("btn-km-play");
    if (this.timer) {
      this.stop();
    } else {
      if (this.converged) this.reset();
      if (btn) btn.textContent = "Pausar";
      this.timer = setInterval(() => this.step(), 700);
    }
  },

  stop() {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    const btn = document.getElementById("btn-km-play");
    if (btn) btn.textContent = "Reproducir";
  },

  updateStatus(msg) {
    const iterEl = document.getElementById("km-sim-iter");
    const stEl = document.getElementById("km-sim-status");
    if (iterEl) iterEl.textContent = `Iteración: ${this.iter}`;
    if (stEl) stEl.textContent = msg;
  },

  draw() {
    const ctx = this.ctx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // Cuadricula sutil
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (let x = 60; x < 900; x += 60) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 300); ctx.stroke();
    }
    for (let y = 50; y < 300; y += 50) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(900, y); ctx.stroke();
    }

    // Lineas tenues punto -> centroide
    this.points.forEach((p) => {
      if (p.cluster >= 0) {
        const c = this.centroids[p.cluster];
        ctx.strokeStyle = this.colors[p.cluster] + "28";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(c.x, c.y);
        ctx.stroke();
      }
    });

    // Puntos
    this.points.forEach((p) => {
      ctx.fillStyle = p.cluster >= 0 ? this.colors[p.cluster] : "#94a3b8";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // Trayectorias de centroides
    this.trails.forEach((trail, idx) => {
      if (trail.length < 2) return;
      ctx.strokeStyle = "#0f172a";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      trail.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // Centroides
    this.centroids.forEach((c, idx) => {
      ctx.fillStyle = this.colors[idx];
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(c.x, c.y, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 11px Plus Jakarta Sans";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`C${idx}`, c.x, c.y);
    });
  },
};

/* =====================================================================
   LABORATORIO INTERACTIVO CNN (CANVAS + GALERIA + FEATURE MAPS)
   ===================================================================== */
const DigitLab = {
  canvas: null,
  ctx: null,
  drawing: false,

  init() {
    this.canvas = document.getElementById("canvas-digit");
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext("2d");
    this.clear();

    const getPos = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      return {
        x: ((clientX - rect.left) / rect.width) * this.canvas.width,
        y: ((clientY - rect.top) / rect.height) * this.canvas.height,
      };
    };

    const start = (e) => {
      e.preventDefault();
      this.drawing = true;
      const pos = getPos(e);
      this.ctx.beginPath();
      this.ctx.moveTo(pos.x, pos.y);
    };

    const move = (e) => {
      if (!this.drawing) return;
      e.preventDefault();
      const pos = getPos(e);
      this.ctx.lineTo(pos.x, pos.y);
      this.ctx.strokeStyle = "#ffffff";
      this.ctx.lineWidth = 18;
      this.ctx.lineCap = "round";
      this.ctx.lineJoin = "round";
      this.ctx.stroke();
    };

    const end = () => {
      if (!this.drawing) return;
      this.drawing = false;
      this.predictFromCanvas();
    };

    this.canvas.addEventListener("mousedown", start);
    this.canvas.addEventListener("mousemove", move);
    window.addEventListener("mouseup", end);
    this.canvas.addEventListener("touchstart", start, { passive: false });
    this.canvas.addEventListener("touchmove", move, { passive: false });
    this.canvas.addEventListener("touchend", end);

    document.getElementById("btn-digit-clear")?.addEventListener("click", () => this.clear());
    document.getElementById("btn-digit-predict")?.addEventListener("click", () => this.predictFromCanvas());
  },

  clear() {
    if (!this.ctx) return;
    this.ctx.fillStyle = "#000000";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
  },

  loadMatrix28(matrix) {
    this.clear();
    const tmp = document.createElement("canvas");
    tmp.width = 28;
    tmp.height = 28;
    const tctx = tmp.getContext("2d");
    const imgData = tctx.createImageData(28, 28);
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = matrix[r][c];
        const idx = (r * 28 + c) * 4;
        imgData.data[idx] = v;
        imgData.data[idx + 1] = v;
        imgData.data[idx + 2] = v;
        imgData.data[idx + 3] = 255;
      }
    }
    tctx.putImageData(imgData, 0, 0);
    this.ctx.imageSmoothingEnabled = false;
    this.ctx.drawImage(tmp, 0, 0, this.canvas.width, this.canvas.height);
    this.predictMatrix(matrix);
  },

  getMatrix28() {
    const tmp = document.createElement("canvas");
    tmp.width = 28;
    tmp.height = 28;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(this.canvas, 0, 0, 28, 28);
    const data = tctx.getImageData(0, 0, 28, 28).data;
    const matrix = [];
    for (let r = 0; r < 28; r++) {
      const row = [];
      for (let c = 0; c < 28; c++) {
        row.push(data[(r * 28 + c) * 4]);
      }
      matrix.push(row);
    }
    return matrix;
  },

  async predictFromCanvas() {
    await this.predictMatrix(this.getMatrix28());
  },

  async predictMatrix(matrix) {
    try {
      const resp = await fetch("/api/predecir_digito", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pixeles: matrix }),
      });
      const res = await resp.json();
      if (!res.ok) return;

      document.getElementById("cnn-live-pred").textContent = res.predicho;
      document.getElementById("cnn-live-conf").textContent = `${res.confianza}%`;
      renderCnnLiveProbs(res.probabilidades);
      this.renderFeatureMaps("fmaps-conv1", res.conv1_maps);
      this.renderFeatureMaps("fmaps-conv2", res.conv2_maps);
    } catch (e) {
      console.error("Error prediciendo digito:", e);
    }
  },

  renderFeatureMaps(containerId, maps) {
    const cont = document.getElementById(containerId);
    if (!cont || !maps) return;
    cont.innerHTML = "";

    maps.forEach((m) => {
      const size = m.length;
      const tile = document.createElement("div");
      tile.className = "fmap-tile";
      const cv = document.createElement("canvas");
      cv.width = size;
      cv.height = size;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(size, size);

      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          const val = m[r][c];
          const idx = (r * size + c) * 4;
          // Mapa de calor indigo -> cyan -> blanco
          img.data[idx] = Math.min(255, Math.round(val * 0.45));
          img.data[idx + 1] = Math.min(255, Math.round(val * 0.85));
          img.data[idx + 2] = Math.min(255, Math.round(45 + val * 0.85));
          img.data[idx + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      tile.appendChild(cv);
      cont.appendChild(tile);
    });
  },

  renderGallery(galeria) {
    const cont = document.getElementById("mnist-gallery");
    if (!cont || !galeria) return;
    cont.innerHTML = "";
    galeria.forEach((item) => {
      const btn = document.createElement("button");
      btn.className = "mnist-thumb";
      btn.title = `Real: ${item.real} | Predicho: ${item.predicho} (${item.confianza}%)`;
      const cv = document.createElement("canvas");
      cv.width = 28;
      cv.height = 28;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(28, 28);
      for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
          const v = item.pixeles[r][c];
          const idx = (r * 28 + c) * 4;
          img.data[idx] = v;
          img.data[idx + 1] = v;
          img.data[idx + 2] = v;
          img.data[idx + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      btn.appendChild(cv);
      btn.addEventListener("click", () => this.loadMatrix28(item.pixeles));
      cont.appendChild(btn);
    });
  },
};
