/* Sensor wajah dan plat nomor: seluruh proses berjalan di browser (ONNX Runtime Web). */
(() => {
  "use strict";

  /* ---------- Konfigurasi ---------- */
  const CONFIG = {
    modelUrl: "model/best.onnx",
    // Urutan harus sama dengan data.yaml saat training (0 = face, 1 = plate)
    classNames: ["face", "plate"],
    labels: { face: "Wajah", plate: "Plat nomor" },
    defaultInputSize: 640, // dipakai jika ukuran input tidak terbaca dari model
    iouThreshold: 0.7,     // sama dengan default Ultralytics
    minConf: 0.05,         // deteksi di bawah ini dibuang; slider tidak bisa lebih rendah
    maxSide: 4096,         // gambar lebih besar dikecilkan agar tidak kehabisan memori
    boxPadding: 0.08,      // kotak diperlebar 8% agar tepi objek ikut tertutup
  };

  const $ = (id) => document.getElementById(id);
  const nice = (name) => CONFIG.labels[name] || name;

  /* ---------- State ---------- */
  let session = null;
  let inputName = null;
  let outputName = null;
  let inputSize = CONFIG.defaultInputSize;
  let modelReady = null; // Promise

  let original = null;   // canvas gambar asli
  let detections = [];   // hasil inferensi (sudah NMS), skala gambar asli
  let inferMs = 0;
  let currentFile = null;
  let jobId = 0;
  let rafPending = false;

  /* ---------- Util UI ---------- */
  const showError = (msg) => { $("error").textContent = msg || ""; $("error").hidden = !msg; };
  const nextPaint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 20)));

  function setModelStatus(text, pct) {
    const el = $("modelStatus");
    if (!text) { el.hidden = true; return; }
    el.hidden = false;
    $("modelStatusText").textContent = text;
    const bar = $("modelBar");
    bar.hidden = pct == null;
    if (pct != null) bar.value = pct;
  }

  /* ---------- Muat model ---------- */
  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(
        res.status === 404
          ? "File model tidak ditemukan. Pastikan model/best.onnx sudah ada di folder proyek."
          : "Model gagal diunduh (HTTP " + res.status + ")."
      );
    }
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onProgress(got / total);
    }
    const out = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }

  function readInputSize() {
    // Ukuran input biasanya [1, 3, 640, 640]. API metadata berbeda antar versi, jadi dicoba beberapa bentuk.
    try {
      const meta = session.inputMetadata;
      const first = Array.isArray(meta) ? meta[0] : meta && meta[inputName];
      const shape = (first && (first.shape || first.dimensions)) || [];
      const h = Number(shape[2]);
      const w = Number(shape[3]);
      if (h > 0 && w > 0 && h === w) return h;
    } catch (_) { /* pakai default */ }
    return CONFIG.defaultInputSize;
  }

  async function loadModel() {
    if (typeof WebAssembly === "undefined") {
      throw new Error("Browser Anda tidak mendukung WebAssembly. Gunakan Chrome, Edge, Firefox, atau Safari terbaru.");
    }
    setModelStatus("Mengunduh model…", 0);
    const bytes = await fetchWithProgress(CONFIG.modelUrl, (p) => setModelStatus("Mengunduh model…", p));
    setModelStatus("Menyiapkan model…", null);

    ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href; // harus URL absolut
    ort.env.wasm.numThreads = 1; // 1 thread: tidak butuh header khusus (cross-origin isolation)
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    inputName = session.inputNames[0];
    outputName = session.outputNames[0];
    inputSize = readInputSize();
    setModelStatus(null);
  }

  /* ---------- Decode gambar ---------- */
  async function decodeImage(file) {
    let source;
    try {
      source = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch (_) {
      try {
        source = await createImageBitmap(file);
      } catch (__) {
        source = await new Promise((resolve, reject) => {
          const url = URL.createObjectURL(file);
          const img = new Image();
          img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
          img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode")); };
          img.src = url;
        });
      }
    }
    const sw = source.width || source.naturalWidth;
    const sh = source.height || source.naturalHeight;
    const k = Math.min(1, CONFIG.maxSide / Math.max(sw, sh));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(sw * k));
    canvas.height = Math.max(1, Math.round(sh * k));
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    if (source.close) source.close();
    return canvas;
  }

  /* ---------- Preprocess (letterbox) ---------- */
  function preprocess(canvas, size) {
    const w = canvas.width, h = canvas.height;
    const scale = Math.min(size / w, size / h);
    const nw = Math.round(w * scale), nh = Math.round(h * scale);
    const padX = Math.floor((size - nw) / 2), padY = Math.floor((size - nh) / 2);

    const tmp = document.createElement("canvas");
    tmp.width = tmp.height = size;
    const ctx = tmp.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(canvas, padX, padY, nw, nh);

    const rgba = ctx.getImageData(0, 0, size, size).data;
    const plane = size * size;
    const data = new Float32Array(3 * plane);
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      data[i] = rgba[p] / 255;
      data[plane + i] = rgba[p + 1] / 255;
      data[2 * plane + i] = rgba[p + 2] / 255;
    }
    return { tensor: new ort.Tensor("float32", data, [1, 3, size, size]), scale, padX, padY };
  }

  /* ---------- Postprocess (YOLOv8) ---------- */
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function nms(boxes, thr) {
    boxes.sort((a, b) => b[4] - a[4]);
    const kept = [];
    for (const b of boxes) {
      if (kept.every((k) => k[5] !== b[5] || iou(k, b) < thr)) kept.push(b);
    }
    return kept;
  }

  function postprocess(output, prep, imgW, imgH) {
    const dims = output.dims; // YOLOv8: [1, 4+nc, N]
    const nc = CONFIG.classNames.length;
    let channels, count, at;
    if (dims.length === 3 && dims[1] === 4 + nc) {
      channels = dims[1]; count = dims[2];
      at = (c, i) => output.data[c * count + i];
    } else if (dims.length === 3 && dims[2] === 4 + nc) {
      channels = dims[2]; count = dims[1];
      at = (c, i) => output.data[i * channels + c];
    } else {
      throw new Error(
        "Format keluaran model tidak sesuai (" + dims.join("×") + "). " +
        "Ekspor ulang dari YOLOv8 dengan format=onnx tanpa nms, dan pastikan jumlah kelas = " + nc + "."
      );
    }

    const found = [];
    for (let i = 0; i < count; i++) {
      let best = -1, bestScore = 0;
      for (let c = 0; c < nc; c++) {
        const s = at(4 + c, i);
        if (s > bestScore) { bestScore = s; best = c; }
      }
      if (best < 0 || bestScore < CONFIG.minConf) continue;
      const cx = at(0, i), cy = at(1, i), w = at(2, i), h = at(3, i);
      // Kembalikan dari ruang letterbox ke ruang gambar asli
      let x1 = (cx - w / 2 - prep.padX) / prep.scale;
      let y1 = (cy - h / 2 - prep.padY) / prep.scale;
      let x2 = (cx + w / 2 - prep.padX) / prep.scale;
      let y2 = (cy + h / 2 - prep.padY) / prep.scale;
      x1 = Math.min(Math.max(x1, 0), imgW); x2 = Math.min(Math.max(x2, 0), imgW);
      y1 = Math.min(Math.max(y1, 0), imgH); y2 = Math.min(Math.max(y2, 0), imgH);
      if (x2 - x1 < 1 || y2 - y1 < 1) continue;
      found.push([x1, y1, x2, y2, bestScore, best]);
    }
    return nms(found, CONFIG.iouThreshold).map(([x1, y1, x2, y2, score, cls]) => ({
      box: [x1, y1, x2, y2], score, label: CONFIG.classNames[cls],
    }));
  }

  /* ---------- Blur ---------- */
  function boxSizesForGauss(sigma, n) {
    const ideal = Math.sqrt((12 * sigma * sigma) / n + 1);
    let wl = Math.floor(ideal);
    if (wl % 2 === 0) wl--;
    const wu = wl + 2;
    const m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
    return Array.from({ length: n }, (_, i) => (i < m ? wl : wu));
  }

  // Satu lintasan box blur (tepi di-clamp), horizontal atau vertikal, untuk kanal RGB
  function boxPass(src, dst, w, h, r, horizontal) {
    const len = horizontal ? w : h;
    const lines = horizontal ? h : w;
    const stride = horizontal ? 4 : w * 4;
    const lineStep = horizontal ? w * 4 : 4;
    const inv = 1 / (2 * r + 1);
    for (let l = 0; l < lines; l++) {
      const base = l * lineStep;
      for (let ch = 0; ch < 3; ch++) {
        const at = (i) => src[base + (i < 0 ? 0 : i >= len ? len - 1 : i) * stride + ch];
        let acc = 0;
        for (let j = -r; j <= r; j++) acc += at(j);
        for (let i = 0; i < len; i++) {
          dst[base + i * stride + ch] = acc * inv;
          acc += at(i + r + 1) - at(i - r);
        }
      }
      for (let i = 0; i < len; i++) dst[base + i * stride + 3] = src[base + i * stride + 3];
    }
  }

  function blurRegion(ctx, box, strength) {
    const W = ctx.canvas.width, H = ctx.canvas.height;
    const padX = (box[2] - box[0]) * CONFIG.boxPadding;
    const padY = (box[3] - box[1]) * CONFIG.boxPadding;
    const x1 = Math.max(0, Math.floor(box[0] - padX)), y1 = Math.max(0, Math.floor(box[1] - padY));
    const x2 = Math.min(W, Math.ceil(box[2] + padX)), y2 = Math.min(H, Math.ceil(box[3] + padY));
    const w = x2 - x1, h = y2 - y1;
    if (w < 2 || h < 2) return;

    // Ukuran kernel proporsional dengan objek (sama seperti versi Python), sigma seperti OpenCV
    const k = Math.max(3, Math.floor((Math.max(w, h) * strength) / 100));
    const sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
    const img = ctx.getImageData(x1, y1, w, h);
    const a = img.data;
    const b = new Uint8ClampedArray(a.length);
    for (const size of boxSizesForGauss(sigma, 3)) {
      const r = (size - 1) / 2;
      boxPass(a, b, w, h, r, true);
      boxPass(b, a, w, h, r, false);
    }
    ctx.putImageData(img, x1, y1);
  }

  /* ---------- Render ---------- */
  function selectedClasses() {
    return new Set([...$("classes").querySelectorAll("input:checked")].map((b) => b.value));
  }

  function render() {
    if (!original) return;
    const conf = Number($("conf").value) / 100;
    const strength = Number($("strength").value);
    const classes = selectedClasses();
    const visible = detections.filter((d) => d.score >= conf && classes.has(d.label));

    const before = $("before"), after = $("after");
    for (const c of [before, after]) { c.width = original.width; c.height = original.height; }
    before.getContext("2d").drawImage(original, 0, 0);
    const actx = after.getContext("2d", { willReadFrequently: true });
    actx.drawImage(original, 0, 0);
    for (const d of visible) blurRegion(actx, d.box, strength);

    const counts = {};
    visible.forEach((d) => { counts[d.label] = (counts[d.label] || 0) + 1; });
    const stats = $("stats");
    stats.innerHTML = "";
    const add = (text, value) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.append(document.createTextNode(text + (value === "" ? "" : " ")));
      if (value !== "") { const b = document.createElement("b"); b.textContent = value; chip.append(b); }
      stats.append(chip);
    };
    const names = Object.keys(counts);
    if (!names.length) add("Tidak ada objek yang disensor", "");
    names.forEach((n) => add(nice(n), counts[n]));
    add("Waktu deteksi", inferMs + " ms");
  }

  function scheduleRender() {
    if (rafPending || !original) return;
    rafPending = true;
    requestAnimationFrame(() => { rafPending = false; render(); });
  }

  /* ---------- Alur utama ---------- */
  async function handleFile(file) {
    showError("");
    if (!file.type.startsWith("image/")) {
      showError("File harus berupa gambar (JPG, PNG, atau WEBP).");
      return;
    }
    const id = ++jobId;
    currentFile = file;
    $("dropTitle").textContent = file.name + " (klik untuk ganti)";
    $("drop").classList.add("compact");
    $("result").hidden = false;
    $("busy").hidden = false;
    $("busyText").textContent = session ? "Mendeteksi…" : "Menunggu model…";

    try {
      const canvas = await decodeImage(file);
      if (id !== jobId) return;
      await modelReady;
      if (id !== jobId) return;
      $("busyText").textContent = "Mendeteksi…";
      await nextPaint();

      const t0 = performance.now();
      const prep = preprocess(canvas, inputSize);
      const out = await session.run({ [inputName]: prep.tensor });
      const result = postprocess(out[outputName], prep, canvas.width, canvas.height);
      inferMs = Math.round(performance.now() - t0);
      if (id !== jobId) return;

      original = canvas;
      detections = result;
      render();
    } catch (err) {
      if (id !== jobId) return;
      console.error(err);
      $("result").hidden = true;
      showError(
        err.message === "decode"
          ? "File tidak bisa dibaca sebagai gambar. Gunakan JPG, PNG, atau WEBP."
          : err.message || "Terjadi kesalahan saat memproses gambar."
      );
    } finally {
      if (id === jobId) $("busy").hidden = true;
    }
  }

  function download() {
    if (!original) return;
    $("after").toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const base = currentFile ? currentFile.name.replace(/\.[^.]+$/, "") : "gambar";
      a.href = url;
      a.download = base + "-sensor.jpg";
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, "image/jpeg", 0.92);
  }

  /* ---------- Pasang event ---------- */
  function init() {
    // Pilihan kelas
    $("classes").innerHTML = "";
    CONFIG.classNames.forEach((name) => {
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox"; box.value = name; box.checked = true;
      box.addEventListener("change", scheduleRender);
      label.append(box, document.createTextNode(nice(name)));
      $("classes").append(label);
    });

    $("conf").min = Math.round(CONFIG.minConf * 100);
    $("conf").addEventListener("input", () => { $("confOut").textContent = $("conf").value + "%"; scheduleRender(); });
    $("strength").addEventListener("input", () => { $("strengthOut").textContent = $("strength").value; scheduleRender(); });
    $("slider").addEventListener("input", (e) => $("stage").style.setProperty("--pos", e.target.value + "%"));

    $("file").addEventListener("change", (e) => e.target.files[0] && handleFile(e.target.files[0]));
    const drop = $("drop");
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]));

    $("download").addEventListener("click", download);
    $("reset").addEventListener("click", () => {
      jobId++;
      original = null; detections = []; currentFile = null;
      $("file").value = "";
      $("dropTitle").textContent = "Pilih gambar atau seret ke sini";
      drop.classList.remove("compact");
      $("result").hidden = true;
      showError("");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    modelReady = loadModel();
    modelReady.catch((err) => {
      console.error(err);
      setModelStatus(null);
      const hint = location.protocol === "file:"
        ? " Buka lewat server lokal (python -m http.server), bukan dengan klik dua kali pada file."
        : "";
      showError((err.message || "Model gagal dimuat.") + hint);
    });
  }

  init();
})();
