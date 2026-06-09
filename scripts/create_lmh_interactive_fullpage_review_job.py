import argparse
import csv
import html
import json
from pathlib import Path

import fitz


def read_scores(scores_csv: Path):
    with scores_csv.open("r", encoding="utf-8") as f:
        return {int(r["index"]): r for r in csv.DictReader(f)}


def read_manifest(manifest_json: Path):
    data = json.loads(manifest_json.read_text(encoding="utf-8"))
    return {int(m["index"]): m for m in data}


def get_pdf_dimensions(pdf_path: Path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    rect = page.rect
    rot_mat = page.rotation_matrix
    w, h = rect.width, rect.height
    doc.close()
    return w, h, rot_mat


def build_box(idx, m, score, rotation_matrix=None):
    pred = score.get("predicted", "unknown")
    if pred not in {"high", "medium", "low"}:
        return ""

    rect = fitz.Rect(m["bbox"])
    if rotation_matrix is not None:
        rect = rect * rotation_matrix

    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    w = max(0.5, x1 - x0)
    h = max(0.5, y1 - y0)

    text = m.get("text", "")
    reason = score.get("reason", "")

    cls = f"box {pred}"

    data_attrs = {
        "data-index": idx,
        "data-predicted": pred,
        "data-text": text,
        "data-reason": reason,
        "data-current": score.get("current_level", ""),
        "data-bands": score.get("unique_crossing_band_count", ""),
        "data-bandscore": score.get("band_score", ""),
        "data-shapescore": score.get("compact_shape_score", ""),
        "data-symbolcover": score.get("high_symbol_cover_score", ""),
        "data-rastercore": score.get("raster_colored_core_score", ""),
        "data-coredamage": score.get("high_core_raster_damage", ""),
        "data-multibands": score.get("high_multiple_core_band_score", ""),
        "data-textmix": score.get("high_text_mix_score", ""),
        "data-rastercontact": score.get("raster_colored_contact_score", ""),
        "data-contactscore": score.get("contact_score", ""),
        "data-contactlines": score.get("contact_line_count", ""),
        "data-contactcurves": score.get("contact_curve_count", ""),
        "data-contactcoloredlines": score.get("contact_colored_line_count", ""),
        "data-contactcoloredcurves": score.get("contact_colored_curve_count", ""),
    }

    attrs = " ".join(
        f'{html.escape(str(k))}="{html.escape(str(v), quote=True)}"'
        for k, v in data_attrs.items()
    )

    title = (
        f"#{idx}\\n"
        f"Prediction: {pred}\\n"
        f"Text: {text}\\n"
        f"Reason: {reason}"
    )

    return (
        f'<rect class="{cls}" x="{x0:.3f}" y="{y0:.3f}" '
        f'width="{w:.3f}" height="{h:.3f}" {attrs}>'
        f'<title>{html.escape(title)}</title>'
        f'</rect>'
    )


def build_html(page_w, page_h, counts, total, boxes_html, source_pdf_name):
    return f'''<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>DrawerAI LMH Review</title>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: #fafafa;
    overflow: hidden;
  }}

  #reviewShell {{
    display: grid;
    grid-template-columns: 360px 1fr;
    height: 100vh;
    width: 100vw;
  }}

  #leftPanel {{
    background: #ffffff;
    border-right: 1px solid #d8dee8;
    padding: 18px;
    overflow: auto;
    z-index: 40;
    box-shadow: 4px 0 18px rgba(15, 23, 42, 0.08);
  }}

  .panelBrand {{
    font-size: 13px;
    color: #2563eb;
    font-weight: 700;
    margin-bottom: 8px;
  }}

  .panelTitle {{
    font-size: 22px;
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 8px;
    color: #111827;
  }}

  .panelSub {{
    font-size: 13px;
    line-height: 1.45;
    color: #6b7280;
    margin-bottom: 16px;
  }}

  .summaryCards {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 16px;
  }}

  .summaryCard {{
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 12px;
    background: #f9fafb;
  }}

  .summaryValue {{
    font-size: 24px;
    font-weight: 850;
    line-height: 1;
  }}

  .summaryLabel {{
    margin-top: 5px;
    color: #6b7280;
    font-size: 12px;
    font-weight: 650;
  }}

  .summaryHigh {{ color: #dc2626; }}
  .summaryMedium {{ color: #d97706; }}
  .summaryLow {{ color: #16a34a; }}

  .filterBlock {{
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 14px;
    background: #ffffff;
  }}

  .blockTitle {{
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 10px;
    color: #374151;
  }}

  .filterRow {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}

  .filterPill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid #d1d5db;
    border-radius: 999px;
    padding: 7px 10px;
    font-size: 13px;
    font-weight: 700;
    background: #fff;
    cursor: pointer;
  }}

  .filterPill input {{
    margin: 0;
  }}

  #sideSearch {{
    width: 100%;
    box-sizing: border-box;
    border: 1px solid #d1d5db;
    border-radius: 10px;
    padding: 10px 11px;
    font-size: 13px;
    outline: none;
  }}

  #sideSearch:focus {{
    border-color: #2563eb;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
  }}

  #selectedCard {{
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 12px;
    background: #f9fafb;
    min-height: 160px;
  }}

  #selectedCard.empty {{
    color: #6b7280;
    font-size: 13px;
    line-height: 1.5;
  }}

  .selectedTitle {{
    font-size: 17px;
    font-weight: 850;
    margin-bottom: 8px;
  }}

  .metric {{
    display: grid;
    grid-template-columns: 130px 1fr;
    gap: 8px;
    border-bottom: 1px solid #e5e7eb;
    padding: 4px 0;
    font-size: 12px;
  }}

  .metric strong {{
    color: #374151;
  }}

  .navHint {{
    margin-top: 10px;
    padding: 8px 10px;
    border-radius: 10px;
    background: #eef2ff;
    color: #3730a3;
    font-size: 12px;
    font-weight: 700;
  }}

  .pred-high {{ color: #dc2626; font-weight: 800; }}
  .pred-medium {{ color: #d97706; font-weight: 800; }}
  .pred-low {{ color: #16a34a; font-weight: 800; }}

  #canvasPanel {{
    position: relative;
    height: 100vh;
    overflow: hidden;
    background: #fafafa;
  }}

  #viewport {{
    position: absolute;
    inset: 0;
    overflow: auto;
    background: #fafafa;
  }}

  #stage {{
    position: absolute;
    left: 24px;
    top: 24px;
    width: {page_w}px;
    height: {page_h}px;
    background: white;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
    z-index: 2;
  }}

  #scrollSpacer {{
    position: absolute;
    left: 0;
    top: 0;
    background: transparent;
    pointer-events: none;
    z-index: 1;
  }}

  #pdf-canvas {{
    position: absolute;
    left: 0;
    top: 0;
    user-select: none;
    pointer-events: none;
  }}

  #overlay {{
    position: absolute;
    inset: 0;
    width: {page_w}px;
    height: {page_h}px;
  }}

  .box {{
    vector-effect: non-scaling-stroke;
    fill: none;
    cursor: pointer;
    pointer-events: all;
    stroke-width: 1.3;
  }}

  .box.high {{ stroke: #ff0000; }}
  .box.medium {{ stroke: #ff9800; }}
  .box.low {{
    stroke: #00a000;
    display: none;
    stroke-width: 1.0;
  }}

  body.hide-high .box.high {{ display: none; }}
  body.hide-medium .box.medium {{ display: none; }}
  body.show-low .box.low {{ display: inline; }}

  .box:hover {{
    stroke-width: 3.5;
  }}

  .box.selected {{
    stroke: #00bcd4 !important;
    stroke-width: 4.5;
  }}

  #toolbar {{
    position: fixed;
    top: 14px;
    right: 18px;
    z-index: 80;
    background: rgba(255,255,255,0.96);
    border: 1px solid #d1d5db;
    border-radius: 14px;
    padding: 8px;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.18);
    display: flex;
    gap: 6px;
    backdrop-filter: blur(8px);
  }}

  #toolbar button {{
    padding: 8px 10px;
    border-radius: 10px;
    border: 1px solid #d1d5db;
    background: #fff;
    font-size: 12px;
    font-weight: 800;
    cursor: pointer;
  }}

  #toolbar button:hover {{
    background: #f3f4f6;
  }}

  #fitNotice {{
    position: fixed;
    right: 18px;
    bottom: 16px;
    z-index: 70;
    background: rgba(17,24,39,0.86);
    color: white;
    padding: 8px 11px;
    border-radius: 10px;
    font-size: 12px;
  }}

  #minimapContainer {{
    position: fixed;
    right: 18px;
    bottom: 54px;
    width: 170px;
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid #d1d5db;
    border-radius: 12px;
    padding: 6px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.15);
    z-index: 70;
    backdrop-filter: blur(8px);
    user-select: none;
  }}

  #minimapTitle {{
    font-size: 10px;
    font-weight: 800;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  #minimapContent {{
    position: relative;
    width: 100%;
    aspect-ratio: {page_w} / {page_h};
    background: #f3f4f6;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #e5e7eb;
    cursor: crosshair;
  }}

  #minimapCanvas {{
    width: 100%;
    height: 100%;
    display: block;
    pointer-events: none;
  }}

  #minimapViewfinder {{
    position: absolute;
    box-sizing: border-box;
    border: 2px solid #2563eb;
    background: rgba(37, 99, 235, 0.16);
    cursor: move;
    z-index: 5;
    transition: none;
  }}
</style>
</head>
<body class="hide-low">
  <div id="reviewShell">
    <aside id="leftPanel">
      <div class="panelBrand">DrawerAI Review</div>
      <div class="panelTitle">Label Readability Review</div>
      <div class="panelSub">
        Source: <b>{html.escape(source_pdf_name)}</b><br/>
        Review High and Medium obstruction risks. The PDF viewport dynamically scales to perfect vector sharpness.
      </div>

      <div class="summaryCards">
        <div class="summaryCard"><div class="summaryValue summaryHigh">{counts["high"]}</div><div class="summaryLabel">High</div></div>
        <div class="summaryCard"><div class="summaryValue summaryMedium">{counts["medium"]}</div><div class="summaryLabel">Medium</div></div>
        <div class="summaryCard"><div class="summaryValue summaryLow">{counts["low"]}</div><div class="summaryLabel">Low</div></div>
        <div class="summaryCard"><div class="summaryValue">{total}</div><div class="summaryLabel">Total labels</div></div>
      </div>

      <div class="filterBlock">
        <div class="blockTitle">Visibility</div>
        <div class="filterRow">
          <label class="filterPill"><input id="sideToggleHigh" type="checkbox" checked> High</label>
          <label class="filterPill"><input id="sideToggleMedium" type="checkbox" checked> Medium</label>
          <label class="filterPill"><input id="sideToggleLow" type="checkbox"> Low</label>
        </div>
      </div>

      <div class="filterBlock">
        <div class="blockTitle">Find label</div>
        <input id="sideSearch" placeholder="Search index or text, e.g. 30 or NL3 - 34" />
      </div>

      <div class="filterBlock">
        <div class="blockTitle">Selected label</div>
        <div id="selectedCard" class="empty">Click any red/orange box on the drawing, or use Next/Prev, to inspect metrics.</div>
      </div>
    </aside>

    <main id="canvasPanel">
      <div id="toolbar">
        <button onclick="fitToScreen()">Fit</button>
        <button onclick="goToPreviousLabel()">‹ Prev</button>
        <button onclick="goToNextLabel()">Next ›</button>
        <button onclick="zoomOut()">−</button>
        <button onclick="zoomIn()">+</button>
        <button onclick="setZoom(1)">100%</button>
        <button onclick="setZoom(1.5)">150%</button>
        <button onclick="setZoom(2)">200%</button>
        <button onclick="setZoom(3)">300%</button>
      </div>

      <div id="viewport">
        <div id="stage">
          <canvas id="pdf-canvas"></canvas>
          <svg id="overlay" viewBox="0 0 {page_w} {page_h}" xmlns="http://www.w3.org/2000/svg">
            {boxes_html}
          </svg>
        </div>
      </div>

      <div id="minimapContainer">
        <div id="minimapTitle">
          <span>Drawing Map</span>
          <span id="minimapZoomText">100%</span>
        </div>
        <div id="minimapContent">
          <canvas id="minimapCanvas"></canvas>
          <div id="minimapViewfinder"></div>
        </div>
      </div>

      <div id="fitNotice">Fit to screen view</div>
    </main>
  </div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.4.120/pdf.min.js"></script>
<script>
  const pdfjsLib = window.pdfjsLib || window['pdfjs-dist/build/pdf'];
  if (!pdfjsLib) {{
    console.error("PDF.js library not loaded!");
    alert("PDF.js library failed to load. Please check your network connection.");
  }} else {{
    pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.4.120/pdf.worker.min.js';
  }}

  const body = document.body;
  const viewport = document.getElementById("viewport");
  const stage = document.getElementById("stage");
  const canvas = document.getElementById("pdf-canvas");
  const overlay = document.getElementById("overlay");
  const selectedCard = document.getElementById("selectedCard");
  const PAGE_W = {page_w};
  const PAGE_H = {page_h};
  let currentZoom = 1;
  let selected = null;
  let pdfDoc = null;
  let currentRenderTask = null;

  function row(label, value) {{
    return `<div class="metric"><strong>${{label}}</strong><span>${{value || ""}}</span></div>`;
  }}

  let lastRenderedZoom = null;
  let lastRenderedRect = {{ x: 0, y: 0, w: 0, h: 0 }};
  let scrollTimeout = null;
  let zoomFocusPageX = PAGE_W / 2;
  let zoomFocusPageY = PAGE_H / 2;
  let programmaticScrollLeft = 0;
  let programmaticScrollTop = 0;

  function renderPDFPage(scale, force=false) {{
    if (!pdfDoc) return;
    
    // Set overall stage and overlay sizes immediately (takes 0ms)
    stage.style.width = `${{PAGE_W * scale}}px`;
    stage.style.height = `${{PAGE_H * scale}}px`;

    overlay.style.width = `${{PAGE_W * scale}}px`;
    overlay.style.height = `${{PAGE_H * scale}}px`;
    overlay.setAttribute("width", PAGE_W * scale);
    overlay.setAttribute("height", PAGE_H * scale);

    // Get viewport scroll bounds
    const scrollLeft = viewport.scrollLeft;
    const scrollTop = viewport.scrollTop;
    const clientWidth = viewport.clientWidth;
    const clientHeight = viewport.clientHeight;

    const offsetX = stage.offsetLeft;
    const offsetY = stage.offsetTop;

    const visibleLeft = Math.max(0, scrollLeft - offsetX);
    const visibleRight = Math.min(PAGE_W * scale, scrollLeft + clientWidth - offsetX);
    const visibleTop = Math.max(0, scrollTop - offsetY);
    const visibleBottom = Math.min(PAGE_H * scale, scrollTop + clientHeight - offsetY);

    if (visibleLeft >= visibleRight || visibleTop >= visibleBottom) return;

    const vX = visibleLeft;
    const vY = visibleTop;
    const vW = visibleRight - visibleLeft;
    const vH = visibleBottom - visibleTop;

    const safety = 150; // px safety margin
    const inside = 
      !force &&
      lastRenderedZoom === scale &&
      vX >= lastRenderedRect.x + safety &&
      (vX + vW) <= (lastRenderedRect.x + lastRenderedRect.w - safety) &&
      vY >= lastRenderedRect.y + safety &&
      (vY + vH) <= (lastRenderedRect.y + lastRenderedRect.h - safety);

    if (inside) {{
      return;
    }}

    if (currentRenderTask) {{
      currentRenderTask.cancel();
    }}

    pdfDoc.getPage(1).then(page => {{
      const dpr = window.devicePixelRatio || 1;
      const buffer = 400; // px overscan padding
      let cropLeft = Math.max(0, visibleLeft - buffer);
      let cropRight = Math.min(PAGE_W * scale, visibleRight + buffer);
      let cropTop = Math.max(0, visibleTop - buffer);
      let cropBottom = Math.min(PAGE_H * scale, visibleBottom + buffer);

      const stageX = cropLeft;
      const stageY = cropTop;
      const stageW = cropRight - cropLeft;
      const stageH = cropBottom - cropTop;

      const pdfX = stageX / scale;
      const pdfY = stageY / scale;

      const offscreen = document.createElement("canvas");
      offscreen.width = stageW * dpr;
      offscreen.height = stageH * dpr;
      const offCtx = offscreen.getContext("2d");

      const renderScale = scale * dpr;
      const renderViewport = page.getViewport({{
        scale: renderScale,
        offsetX: -pdfX * renderScale,
        offsetY: -pdfY * renderScale
      }});

      const renderContext = {{
        canvasContext: offCtx,
        viewport: renderViewport
      }};

      currentRenderTask = page.render(renderContext);
      currentRenderTask.promise.then(() => {{
        canvas.width = offscreen.width;
        canvas.height = offscreen.height;
        canvas.style.left = `${{stageX}}px`;
        canvas.style.top = `${{stageY}}px`;
        canvas.style.width = `${{stageW}}px`;
        canvas.style.height = `${{stageH}}px`;

        const ctx = canvas.getContext("2d");
        ctx.drawImage(offscreen, 0, 0);

        lastRenderedZoom = scale;
        lastRenderedRect = {{ x: stageX, y: stageY, w: stageW, h: stageH }};
        currentRenderTask = null;

        setTimeout(updateMinimap, 0);
      }}).catch(err => {{
        if (err.name !== "RenderingCancelledException") {{
          console.error("PDF.js render error:", err);
        }}
      }});
    }});
  }}

  function handleScroll() {{
    if (!pdfDoc) return;

    if (viewport.scrollLeft === programmaticScrollLeft && viewport.scrollTop === programmaticScrollTop) {{
      return;
    }}

    const offsetX = stage.offsetLeft;
    const offsetY = stage.offsetTop;
    zoomFocusPageX = (viewport.scrollLeft + viewport.clientWidth / 2 - offsetX) / currentZoom;
    zoomFocusPageY = (viewport.scrollTop + viewport.clientHeight / 2 - offsetY) / currentZoom;

    const scrollLeft = viewport.scrollLeft;
    const scrollTop = viewport.scrollTop;
    const clientWidth = viewport.clientWidth;
    const clientHeight = viewport.clientHeight;

    const visibleLeft = Math.max(0, scrollLeft - offsetX);
    const visibleRight = Math.min(PAGE_W * currentZoom, scrollLeft + clientWidth - offsetX);
    const visibleTop = Math.max(0, scrollTop - offsetY);
    const visibleBottom = Math.min(PAGE_H * currentZoom, scrollTop + clientHeight - offsetY);

    if (visibleLeft >= visibleRight || visibleTop >= visibleBottom) return;

    const vX = visibleLeft;
    const vY = visibleTop;
    const vW = visibleRight - visibleLeft;
    const vH = visibleBottom - visibleTop;

    const safety = 150;
    const inside = 
      lastRenderedZoom === currentZoom &&
      vX >= lastRenderedRect.x + safety &&
      (vX + vW) <= (lastRenderedRect.x + lastRenderedRect.w - safety) &&
      vY >= lastRenderedRect.y + safety &&
      (vY + vH) <= (lastRenderedRect.y + lastRenderedRect.h - safety);

    if (inside) return;

    if (scrollTimeout) clearTimeout(scrollTimeout);
    scrollTimeout = setTimeout(() => {{
      renderPDFPage(currentZoom);
    }}, 60);
  }}

  function applyZoom(z, center=false) {{
    const oldZoom = currentZoom;
    currentZoom = z;

    const viewport = document.getElementById("viewport");
    const scaledW = PAGE_W * z;
    const scaledH = PAGE_H * z;

    const oldW = PAGE_W * oldZoom;
    const oldH = PAGE_H * oldZoom;

    const oldScrollLeft = viewport.scrollLeft;
    const oldScrollTop = viewport.scrollTop;

    const offsetX = Math.max(24, (viewport.clientWidth - scaledW) / 2);
    const offsetY = Math.max(24, (viewport.clientHeight - scaledH) / 2);

    // Update stage and overlay sizes immediately before scroll adjustment to prevent browser scroll clamping/jumping
    stage.style.width = `${{scaledW}}px`;
    stage.style.height = `${{scaledH}}px`;
    overlay.style.width = `${{scaledW}}px`;
    overlay.style.height = `${{scaledH}}px`;
    overlay.setAttribute("width", scaledW);
    overlay.setAttribute("height", scaledH);

    stage.style.left = `${{offsetX}}px`;
    stage.style.top = `${{offsetY}}px`;

    let spacer = document.getElementById("scrollSpacer");
    if (!spacer) {{
      spacer = document.createElement("div");
      spacer.id = "scrollSpacer";
      document.getElementById("viewport").appendChild(spacer);
    }}

    spacer.style.width = `${{scaledW + offsetX * 2}}px`;
    spacer.style.height = `${{scaledH + offsetY * 2}}px`;

    if (center) {{
      viewport.scrollLeft = Math.max(0, zoomFocusPageX * z + offsetX - viewport.clientWidth / 2);
      viewport.scrollTop = Math.max(0, zoomFocusPageY * z + offsetY - viewport.clientHeight / 2);
      programmaticScrollLeft = viewport.scrollLeft;
      programmaticScrollTop = viewport.scrollTop;
    }}

    renderPDFPage(z, true);
  }}

  function fitToScreen() {{
    const viewport = document.getElementById("viewport");
    const pad = 56;
    const sx = (viewport.clientWidth - pad) / PAGE_W;
    const sy = (viewport.clientHeight - pad) / PAGE_H;
    const fit = Math.max(0.06, Math.min(sx, sy));
    applyZoom(fit, false);
    viewport.scrollLeft = 0;
    viewport.scrollTop = 0;
    programmaticScrollLeft = 0;
    programmaticScrollTop = 0;
    
    zoomFocusPageX = PAGE_W / 2;
    zoomFocusPageY = PAGE_H / 2;
    
    document.getElementById("fitNotice").textContent = `Fit view: ${{Math.round(fit * 100)}}%`;
  }}

  function setZoom(z) {{
    applyZoom(z, true);
    document.getElementById("fitNotice").textContent = `Zoom: ${{Math.round(z * 100)}}%`;
  }}

  // Self-healing PDF URL resolver
  let pdfUrl = "./normalized.pdf";
  if (window.location.pathname.startsWith("/review/")) {{
    const parts = window.location.pathname.split("/");
    const jobId = parts[parts.length - 1];
    pdfUrl = `/storage/lmh_jobs/${{jobId}}/normalized.pdf`;
  }}

  function zoomOut() {{
    const next = Math.max(0.06, currentZoom - 0.10);
    applyZoom(next, true);
    document.getElementById("fitNotice").textContent = `Zoom: ${{Math.round(next * 100)}}%`;
  }}

  function zoomIn() {{
    const next = Math.min(5.0, currentZoom + 0.10);
    applyZoom(next, true);
    document.getElementById("fitNotice").textContent = `Zoom: ${{Math.round(next * 100)}}%`;
  }}

  function isBoxVisibleByFilter(box) {{
    const pred = box.dataset.predicted;
    if (pred === "high" && body.classList.contains("hide-high")) return false;
    if (pred === "medium" && body.classList.contains("hide-medium")) return false;
    if (pred === "low" && !body.classList.contains("show-low")) return false;
    return true;
  }}

  function getVisibleBoxes() {{
    return Array.from(document.querySelectorAll(".box"))
      .filter(isBoxVisibleByFilter)
      .sort((a, b) => {{
        const ay = parseFloat(a.getAttribute("y")) || 0;
        const by = parseFloat(b.getAttribute("y")) || 0;
        const ax = parseFloat(a.getAttribute("x")) || 0;
        const bx = parseFloat(b.getAttribute("x")) || 0;
        if (Math.abs(ay - by) > 20) return ay - by;
        return ax - bx;
      }});
  }}

  function getSelectedNavInfo(box) {{
    const boxes = getVisibleBoxes();
    const pos = boxes.indexOf(box);
    if (pos < 0) return "Selected label";
    return `Visible label ${{pos + 1}} of ${{boxes.length}}`;
  }}

  function scrollToBox(box) {{
    const viewport = document.getElementById("viewport");
    const x = parseFloat(box.getAttribute("x")) || 0;
    const y = parseFloat(box.getAttribute("y")) || 0;
    const w = parseFloat(box.getAttribute("width")) || 0;
    const h = parseFloat(box.getAttribute("height")) || 0;

    const stageLeft = parseFloat(stage.style.left) || 0;
    const stageTop = parseFloat(stage.style.top) || 0;

    const centerX = stageLeft + (x + w / 2) * currentZoom;
    const centerY = stageTop + (y + h / 2) * currentZoom;

    viewport.scrollLeft = Math.max(0, centerX - viewport.clientWidth / 2);
    viewport.scrollTop = Math.max(0, centerY - viewport.clientHeight / 2);
    programmaticScrollLeft = viewport.scrollLeft;
    programmaticScrollTop = viewport.scrollTop;
  }}

  function renderSelectedCard(el) {{
    const d = el.dataset;
    const predClass = "pred-" + d.predicted;
    const navInfo = getSelectedNavInfo(el);

    selectedCard.classList.remove("empty");
    selectedCard.innerHTML = `
      <div class="selectedTitle">#${{d.index}} <span class="${{predClass}}">${{d.predicted.toUpperCase()}}</span></div>
      ${{row("Text", d.text)}}
      ${{row("Reason", d.reason)}}
      ${{row("Old level", d.current)}}
      ${{row("Bands", d.bands)}}
      ${{row("Band score", d.bandscore)}}
      ${{row("Shape score", d.shapescore)}}
      ${{row("Symbol cover", d.symbolcover)}}
      ${{row("Raster core", d.rastercore)}}
      ${{row("Core damage", d.coredamage)}}
      ${{row("Multi-band score", d.multibands)}}
      ${{row("Text mix", d.textmix)}}
      ${{row("Raster contact", d.rastercontact)}}
      ${{row("Contact score", d.contactscore)}}
      ${{row("Contact lines", d.contactlines)}}
      ${{row("Contact curves", d.contactcurves)}}
      ${{row("Colored lines", d.contactcoloredlines)}}
      ${{row("Colored curves", d.contactcoloredcurves)}}
      <div class="navHint">${{navInfo}}</div>
    `;
  }}

  function selectBox(box, shouldScroll=true) {{
    if (!box) return;

    if (selected) selected.classList.remove("selected");
    selected = box;
    selected.classList.add("selected");

    const x = parseFloat(box.getAttribute("x")) || 0;
    const y = parseFloat(box.getAttribute("y")) || 0;
    const w = parseFloat(box.getAttribute("width")) || 0;
    const h = parseFloat(box.getAttribute("height")) || 0;
    zoomFocusPageX = x + w / 2;
    zoomFocusPageY = y + h / 2;

    if (shouldScroll) scrollToBox(box);

    renderSelectedCard(box);
  }}

  function goToNextLabel() {{
    const boxes = getVisibleBoxes();
    if (!boxes.length) return;

    let nextIndex = 0;
    if (selected) {{
      const currentIndex = boxes.indexOf(selected);
      nextIndex = currentIndex >= 0 ? (currentIndex + 1) % boxes.length : 0;
    }}

    selectBox(boxes[nextIndex], true);
  }}

  function goToPreviousLabel() {{
    const boxes = getVisibleBoxes();
    if (!boxes.length) return;

    let prevIndex = boxes.length - 1;
    if (selected) {{
      const currentIndex = boxes.indexOf(selected);
      prevIndex = currentIndex >= 0 ? (currentIndex - 1 + boxes.length) % boxes.length : boxes.length - 1;
    }}

    selectBox(boxes[prevIndex], true);
  }}

  if (pdfjsLib) {{
    pdfjsLib.getDocument(pdfUrl).promise.then(pdf => {{
      pdfDoc = pdf;
      
      // Render minimap thumbnail once
      pdf.getPage(1).then(page => {{
        const miniCanvas = document.getElementById("minimapCanvas");
        const miniCtx = miniCanvas.getContext("2d");
        
        const miniWidth = miniCanvas.clientWidth || 156;
        const scale = miniWidth / PAGE_W;
        const viewport = page.getViewport({{ scale: scale }});
        
        miniCanvas.width = viewport.width;
        miniCanvas.height = viewport.height;
        
        page.render({{
          canvasContext: miniCtx,
          viewport: viewport
        }}).promise.then(() => {{
          setTimeout(updateMinimap, 0);
        }});
      }});

      fitToScreen();
    }}).catch(err => {{
      console.error("Error loading PDF:", err);
    }});
  }}

  document.querySelectorAll(".box").forEach(el => {{
    el.addEventListener("click", evt => {{
      evt.stopPropagation();
      selectBox(el, false);
    }});
  }});

  document.getElementById("sideToggleHigh").addEventListener("change", e => {{
    body.classList.toggle("hide-high", !e.target.checked);
  }});

  document.getElementById("sideToggleMedium").addEventListener("change", e => {{
    body.classList.toggle("hide-medium", !e.target.checked);
  }});

  document.getElementById("sideToggleLow").addEventListener("change", e => {{
    body.classList.toggle("show-low", e.target.checked);
  }});

  document.getElementById("sideSearch").addEventListener("keydown", e => {{
    if (e.key !== "Enter") return;
    try {{
      const inputEl = document.getElementById("sideSearch");
      const q = inputEl.value.trim().toLowerCase();
      if (!q) return;

      console.log("Searching for:", q);

      // Support searching by ID (e.g. #367 or box-367) by stripping leading '#' or 'box-'
      const qClean = q.replace(/^#/, "").replace(/^box-/, "").trim();
      console.log("Cleaned query:", qClean);

      const boxes = Array.from(document.querySelectorAll(".box"));
      console.log("Total boxes in DOM:", boxes.length);

      const found = boxes.find(b =>
        String(b.dataset.index) === qClean ||
        String(b.dataset.text || "").toLowerCase().includes(q)
      );

      if (!found) {{
        console.log("No match found for:", q);
        selectedCard.classList.remove("empty");
        selectedCard.innerHTML = `<div class="selectedTitle">No match</div><div style="color:#6b7280;font-size:13px;">No label found for: ${{q}}</div>`;
        return;
      }}

      console.log("Match found! Selecting box:", found.dataset.index);
      selectBox(found, true);
    }} catch (err) {{
      console.error("Error during search execution:", err);
    }}
  }});

  document.addEventListener("keydown", e => {{
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;

    if (e.key === "ArrowRight" || e.key.toLowerCase() === "n") {{
      goToNextLabel();
    }}

    if (e.key === "ArrowLeft" || e.key.toLowerCase() === "p") {{
      goToPreviousLabel();
    }}
  }});

  // Interactive Minimap (Drawing Map Viewfinder Panel)
  const minimapCanvas = document.getElementById("minimapCanvas");
  const minimapViewfinder = document.getElementById("minimapViewfinder");
  const minimapContent = document.getElementById("minimapContent");
  const minimapZoomText = document.getElementById("minimapZoomText");

  function updateMinimap() {{
    if (!minimapCanvas.clientWidth || !minimapCanvas.clientHeight) return;

    const scaledW = PAGE_W * currentZoom;
    const scaledH = PAGE_H * currentZoom;
    const viewport = document.getElementById("viewport");
    
    // Stage offset and scrolling bounds
    const stageLeft = parseFloat(stage.style.left) || 0;
    const stageTop = parseFloat(stage.style.top) || 0;

    const vWidth = viewport.clientWidth;
    const vHeight = viewport.clientHeight;

    const leftBound = Math.max(0, (viewport.scrollLeft - stageLeft) / currentZoom);
    const rightBound = Math.min(PAGE_W, (viewport.scrollLeft + vWidth - stageLeft) / currentZoom);
    const topBound = Math.max(0, (viewport.scrollTop - stageTop) / currentZoom);
    const bottomBound = Math.min(PAGE_H, (viewport.scrollTop + vHeight - stageTop) / currentZoom);

    const miniWidth = minimapCanvas.clientWidth;
    const miniHeight = minimapCanvas.clientHeight;

    // Viewfinder dimensions relative to minimap width/height
    const fLeft = (leftBound / PAGE_W) * miniWidth;
    const fWidth = ((rightBound - leftBound) / PAGE_W) * miniWidth;
    const fTop = (topBound / PAGE_H) * miniHeight;
    const fHeight = ((bottomBound - topBound) / PAGE_H) * miniHeight;

    minimapViewfinder.style.left = `${{fLeft}}px`;
    minimapViewfinder.style.width = `${{fWidth}}px`;
    minimapViewfinder.style.top = `${{fTop}}px`;
    minimapViewfinder.style.height = `${{fHeight}}px`;

    minimapZoomText.textContent = `${{Math.round(currentZoom * 100)}}%`;
  }}

  // Center drawing viewport on clicked minimap coordinate
  function scrollViewportToMinimapClick(e) {{
    const rect = minimapContent.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    const targetPctX = clickX / rect.width;
    const targetPctY = clickY / rect.height;

    const viewport = document.getElementById("viewport");
    const stageLeft = parseFloat(stage.style.left) || 0;
    const stageTop = parseFloat(stage.style.top) || 0;

    const targetStageX = targetPctX * PAGE_W;
    const targetStageY = targetPctY * PAGE_H;

    zoomFocusPageX = targetStageX;
    zoomFocusPageY = targetStageY;

    const targetScrollLeft = targetStageX * currentZoom + stageLeft - viewport.clientWidth / 2;
    const targetScrollTop = targetStageY * currentZoom + stageTop - viewport.clientHeight / 2;

    viewport.scrollLeft = Math.max(0, targetScrollLeft);
    viewport.scrollTop = Math.max(0, targetScrollTop);
    programmaticScrollLeft = viewport.scrollLeft;
    programmaticScrollTop = viewport.scrollTop;
  }}

  let isDraggingMinimap = false;

  minimapContent.addEventListener("mousedown", (e) => {{
    isDraggingMinimap = true;
    scrollViewportToMinimapClick(e);
  }});

  window.addEventListener("mouseup", () => {{
    isDraggingMinimap = false;
  }});

  window.addEventListener("mousemove", (e) => {{
    if (isDraggingMinimap) {{
      scrollViewportToMinimapClick(e);
    }}
  }});

  // Hook listeners to synchronize minimap
  document.getElementById("viewport").addEventListener("scroll", () => {{
    updateMinimap();
    handleScroll();
  }});
  window.addEventListener("resize", () => {{
    updateMinimap();
    
    const offsetX = stage.offsetLeft;
    const offsetY = stage.offsetTop;
    zoomFocusPageX = (viewport.scrollLeft + viewport.clientWidth / 2 - offsetX) / currentZoom;
    zoomFocusPageY = (viewport.scrollTop + viewport.clientHeight / 2 - offsetY) / currentZoom;
    
    programmaticScrollLeft = viewport.scrollLeft;
    programmaticScrollTop = viewport.scrollTop;

    renderPDFPage(currentZoom);
  }});
</script>
</body>
</html>
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--scores-csv", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--out-html", required=True)
    parser.add_argument("--source-name", default="")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    scores_csv = Path(args.scores_csv)
    manifest_json = Path(args.manifest_json)
    out_html = Path(args.out_html)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not scores_csv.exists():
        raise FileNotFoundError(f"Scores CSV not found: {scores_csv}")
    if not manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {manifest_json}")

    scores = read_scores(scores_csv)
    manifest = read_manifest(manifest_json)

    page_w, page_h, rot_mat = get_pdf_dimensions(pdf_path)

    counts = {"high": 0, "medium": 0, "low": 0}
    boxes = []

    for idx, score in scores.items():
        pred = score.get("predicted", "unknown")
        if pred in counts:
            counts[pred] += 1

        m = manifest.get(idx)
        if not m:
            continue

        boxes.append(build_box(idx, m, score, rot_mat))

    boxes_html = "\n".join(boxes)
    total = sum(counts.values())
    source_name = args.source_name or pdf_path.name

    html_doc = build_html(
        page_w=page_w,
        page_h=page_h,
        counts=counts,
        total=total,
        boxes_html=boxes_html,
        source_pdf_name=source_name,
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")

    print("Written:", out_html)
    print("Counts:", counts)
    print("Total:", total)


if __name__ == "__main__":
    main()
