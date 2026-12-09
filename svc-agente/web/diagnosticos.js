/* AgroIA — panel de diagnósticos por foto (modelo de visión).
 *
 * Envía la foto a POST /diagnostico del agente, que la reenvía a svc-vision. Se carga
 * después de app.js y usa sus funciones setChatOpen y sendMessage para el botón
 * "Preguntar a AgroIA". El panel y el chat no se abren a la vez.
 */
(() => {
  const MAX_BYTES = 5 * 1024 * 1024;
  const TIPOS = ["image/jpeg", "image/png"];
  // Por debajo de esta confianza se sugiere tomar otra foto.
  const CONFIANZA_BAJA = 0.6;
  const NOMBRES = { sano: "Sano", rona: "Roña", antracnosis: "Antracnosis" };
  const PREGUNTAS = {
    rona: "Mi fruto de aguacate parece tener roña. ¿Qué es y cómo la manejo?",
    antracnosis: "Mi fruto de aguacate parece tener antracnosis. ¿Qué es y cómo la manejo?",
  };

  const $ = (id) => document.getElementById(id);
  const panel = $("diagPanel");
  const launcherDiag = $("diagLauncher");
  const closeBtn = $("closeDiag");
  const fileInput = $("diagFile");
  const drop = $("diagDrop");
  const preview = $("diagPreview");
  const hint = $("diagHint");
  const errorEl = $("diagError");
  const analyzeBtn = $("diagAnalyze");
  const result = $("diagResult");
  const classEl = $("diagClass");
  const confidenceEl = $("diagConfidence");
  const lowEl = $("diagLow");
  const bars = $("diagBars");
  const askBtn = $("diagAsk");
  const resetBtn = $("diagReset");
  const modelEl = $("diagModel");

  let foto = null;
  let previewUrl = null;
  let pregunta = null;

  const pct = (p) => (p * 100).toLocaleString("es-MX", { maximumFractionDigits: 1 }) + " %";

  function setDiagOpen(open) {
    panel.classList.toggle("is-open", open);
    panel.setAttribute("aria-hidden", String(!open));
    launcherDiag.classList.toggle("is-open", open);
    launcherDiag.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("diag-abierto", open);
    if (open) {
      if (typeof setChatOpen === "function") setChatOpen(false);
      setTimeout(() => (foto ? analyzeBtn : drop).focus(), 250);
    }
  }

  function showError(texto) {
    errorEl.textContent = texto;
    errorEl.hidden = !texto;
  }

  function setFoto(archivo) {
    showError("");
    result.hidden = true;
    if (!archivo) return;
    if (!TIPOS.includes(archivo.type)) {
      showError("Solo se aceptan fotos JPG o PNG.");
      return;
    }
    if (archivo.size > MAX_BYTES) {
      showError("La foto no puede pesar más de 5 MB.");
      return;
    }
    foto = archivo;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(archivo);
    preview.src = previewUrl;
    preview.hidden = false;
    hint.hidden = true;
    drop.classList.add("has-photo");
    analyzeBtn.disabled = false;
    analyzeBtn.hidden = false;
  }

  function reset() {
    foto = null;
    fileInput.value = "";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.removeAttribute("src");
    preview.hidden = true;
    hint.hidden = false;
    drop.classList.remove("has-photo");
    result.hidden = true;
    analyzeBtn.hidden = false;
    analyzeBtn.disabled = true;
    showError("");
    drop.focus();
  }

  function setLoadingDiag(loading) {
    analyzeBtn.disabled = loading;
    analyzeBtn.classList.toggle("is-loading", loading);
    analyzeBtn.textContent = loading ? "Analizando…" : "Analizar foto";
    drop.classList.toggle("is-busy", loading);
    fileInput.disabled = loading;
  }

  function showResult(data) {
    classEl.textContent = data.nombre || NOMBRES[data.clase] || data.clase;
    classEl.dataset.clase = data.clase;
    confidenceEl.textContent = "Confianza: " + pct(data.confianza);
    lowEl.hidden = data.confianza >= CONFIANZA_BAJA;

    bars.replaceChildren();
    const ordenadas = Object.entries(data.probabilidades || {}).sort((a, b) => b[1] - a[1]);
    for (const [clase, p] of ordenadas) {
      const li = document.createElement("li");
      li.dataset.clase = clase;
      const label = document.createElement("span");
      label.className = "diag-bar-label";
      label.textContent = NOMBRES[clase] || clase;
      const track = document.createElement("span");
      track.className = "diag-bar-track";
      const fill = document.createElement("span");
      fill.className = "diag-bar-fill";
      // Ancho por la propiedad del DOM (no un atributo style en el HTML).
      fill.style.width = Math.round(p * 100) + "%";
      track.appendChild(fill);
      const value = document.createElement("span");
      value.className = "diag-bar-value";
      value.textContent = pct(p);
      li.append(label, track, value);
      bars.appendChild(li);
    }

    pregunta = PREGUNTAS[data.clase] || null;
    askBtn.hidden = !pregunta;
    if (pregunta) askBtn.textContent = "Preguntar a AgroIA sobre la " + classEl.textContent.toLowerCase();
    modelEl.textContent = "Modelo: " + (data.modelo_version || "desconocido");
    analyzeBtn.hidden = true;
    result.hidden = false;
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function analizar() {
    if (!foto) return;
    showError("");
    setLoadingDiag(true);
    const datos = new FormData();
    datos.append("imagen", foto, foto.name);
    try {
      const res = await fetch("/diagnostico", { method: "POST", body: datos });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        showError(body.detalle || "No se pudo analizar la foto (código " + res.status + ").");
        return;
      }
      showResult(body);
    } catch {
      showError("No pude conectar con el servidor. Verifica que el servicio esté encendido.");
    } finally {
      setLoadingDiag(false);
    }
  }

  launcherDiag.addEventListener("click", () => setDiagOpen(!panel.classList.contains("is-open")));
  closeBtn.addEventListener("click", () => setDiagOpen(false));
  fileInput.addEventListener("change", () => setFoto(fileInput.files[0]));
  analyzeBtn.addEventListener("click", analizar);
  resetBtn.addEventListener("click", reset);
  askBtn.addEventListener("click", () => {
    if (!pregunta) return;
    setDiagOpen(false);
    setChatOpen(true);
    sendMessage(pregunta);
  });

  // Arrastrar y soltar una foto sobre el recuadro.
  for (const evento of ["dragenter", "dragover"]) {
    drop.addEventListener(evento, (e) => { e.preventDefault(); drop.classList.add("is-dragging"); });
  }
  for (const evento of ["dragleave", "drop"]) {
    drop.addEventListener(evento, () => drop.classList.remove("is-dragging"));
  }
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    setFoto(e.dataTransfer.files[0]);
  });
  // El recuadro es un <label>: con teclado, Enter o Espacio abren el selector.
  drop.tabIndex = 0;
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });

  // Abrir el chat cierra este panel; Escape cierra los dos.
  document.getElementById("chatLauncher").addEventListener("click", () => setDiagOpen(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setDiagOpen(false); });
})();
