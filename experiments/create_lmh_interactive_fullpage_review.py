import csv
import json
import html
from pathlib import Path
import fitz


ROOT = Path("output/text_crops_all_electrical_normalized")

PDF_PATH = Path("output/normalized/sample_normalized.pdf")
SCORES_CSV = ROOT / "all_electrical_lmh_scores.csv"
MANIFEST_JSON = ROOT / "text_crops_manifest.json"

OUT_HTML = ROOT / "lmh_interactive_fullpage_review.html"


def read_scores():
    with SCORES_CSV.open("r", encoding="utf-8") as f:
        return {int(r["index"]): r for r in csv.DictReader(f)}


def read_manifest():
    data = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    return {int(m["index"]): m for m in data}


def get_pdf_dimensions():
    doc = fitz.open(PDF_PATH)
    page = doc[0]
    rect = page.rect
    rot_mat = page.rotation_matrix
    w, h = rect.width, rect.height
    doc.close()
    return w, h, rot_mat


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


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

    title = (
        f"#{idx}\\n"
        f"Prediction: {pred}\\n"
        f"Text: {text}\\n"
        f"Reason: {reason}\\n"
        f"bands={score.get('unique_crossing_band_count', '')}, "
        f"bandScore={score.get('band_score', '')}, "
        f"shapeScore={score.get('compact_shape_score', '')}"
    )

    data_attrs = {
        "data-index": idx,
        "data-predicted": pred,
        "data-text": text,
        "data-reason": reason,
        "data-current": score.get("current_level", ""),
        "data-bands": score.get("unique_crossing_band_count", ""),
        "data-bandscore": score.get("band_score", ""),
        "data-shapescore": score.get("compact_shape_score", ""),
        "data-rastercore": score.get("raster_colored_core_score", ""),
        "data-coredamage": score.get("high_core_raster_damage", ""),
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

    return (
        f'<rect class="{cls}" x="{x0:.3f}" y="{y0:.3f}" '
        f'width="{w:.3f}" height="{h:.3f}" {attrs}>'
        f'<title>{html.escape(title)}</title>'
        f'</rect>'
    )


def main():
    scores = read_scores()
    manifest = read_manifest()

    page_w, page_h, rot_mat = get_pdf_dimensions()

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

    html_doc = f'''<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>LMH Interactive Full Page Review</title>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: #111;
  }}

  #toolbar {{
    position: fixed;
    top: 12px;
    left: 12px;
    right: 12px;
    z-index: 20;
    background: rgba(255,255,255,0.96);
    border: 1px solid #ccc;
    border-radius: 10px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    gap: 14px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
    font-size: 14px;
  }}

  #toolbar label {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
  }}

  #toolbar button {{
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid #aaa;
    background: #fff;
    cursor: pointer;
  }}

  #viewport {{
    position: absolute;
    inset: 0;
    overflow: auto;
    background: #222;
  }}

  #stage {{
    position: relative;
    width: {page_w}px;
    height: {page_h}px;
    margin: 70px auto 40px auto;
    background: white;
    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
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
    stroke-width: 1.8;
  }}

  .box.high {{
    stroke: #ff0000;
  }}

  .box.medium {{
    stroke: #ff9800;
  }}

  .box.low {{
    stroke: #00a000;
    display: none;
    stroke-width: 1.0;
  }}

  body.hide-high .box.high {{
    display: none;
  }}

  body.hide-medium .box.medium {{
    display: none;
  }}

  body.show-low .box.low {{
    display: inline;
  }}

  .box:hover {{
    stroke-width: 4.0;
  }}

  .box.selected {{
    stroke: #00e5ff !important;
    stroke-width: 5.0;
  }}

  #details {{
    position: fixed;
    right: 12px;
    top: 76px;
    width: 360px;
    max-height: calc(100vh - 95px);
    overflow: auto;
    z-index: 25;
    background: rgba(255,255,255,0.97);
    border: 1px solid #bbb;
    border-radius: 10px;
    padding: 12px;
    box-shadow: 0 2px 14px rgba(0,0,0,0.25);
    font-size: 13px;
    display: none;
  }}

  #details h3 {{
    margin: 0 0 8px 0;
    font-size: 17px;
  }}

  .metric {{
    display: grid;
    grid-template-columns: 145px 1fr;
    gap: 8px;
    border-bottom: 1px solid #eee;
    padding: 4px 0;
  }}

  .pred-high {{ color: #d00000; font-weight: 700; }}
  .pred-medium {{ color: #c77700; font-weight: 700; }}
  .pred-low {{ color: #008000; font-weight: 700; }}

  #hint {{
    color: #555;
  }}
</style>
</head>
<body class="hide-low">
  <div id="toolbar">
    <strong>LMH Full Page Review</strong>
    <span>High: <b style="color:#d00000">{counts["high"]}</b></span>
    <span>Medium: <b style="color:#c77700">{counts["medium"]}</b></span>
    <span>Low: <b style="color:#008000">{counts["low"]}</b></span>

    <label><input id="toggleHigh" type="checkbox" checked /> High</label>
    <label><input id="toggleMedium" type="checkbox" checked /> Medium</label>
    <label><input id="toggleLow" type="checkbox" /> Low</label>

    <button onclick="setZoom(1)">100%</button>
    <button onclick="setZoom(1.5)">150%</button>
    <button onclick="setZoom(2)">200%</button>
    <button onclick="setZoom(3)">300%</button>
    <span id="hint">Click a box for metrics. Use buttons to zoom dynamically.</span>
  </div>

  <div id="viewport">
    <div id="stage">
      <canvas id="pdf-canvas"></canvas>
      <svg id="overlay" viewBox="0 0 {page_w} {page_h}" xmlns="http://www.w3.org/2000/svg">
        {boxes_html}
      </svg>
    </div>
  </div>

  <div id="details"></div>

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
  const stage = document.getElementById("stage");
  const details = document.getElementById("details");
  const canvas = document.getElementById("pdf-canvas");
  const overlay = document.getElementById("overlay");

  const PAGE_W = {page_w};
  const PAGE_H = {page_h};
  let currentZoom = 1;
  let pdfDoc = null;
  let currentRenderTask = null;

  const viewport = document.getElementById("viewport");
  let lastRenderedZoom = null;
  let lastRenderedRect = {{ x: 0, y: 0, w: 0, h: 0 }};
  let scrollTimeout = null;

  function renderPDFPage(scale, force=false) {{
    if (!pdfDoc) return;
    
    // Set overall stage and overlay sizes immediately
    stage.style.width = `${{PAGE_W * scale}}px`;
    stage.style.height = `${{PAGE_H * scale}}px`;
    stage.style.marginBottom = `${{40 * scale}}px`;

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

    const safety = 150;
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
      const buffer = 400;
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
      }}).catch(err => {{
        if (err.name !== "RenderingCancelledException") {{
          console.error("PDF.js render error:", err);
        }}
      }});
    }});
  }}

  function handleScroll() {{
    if (!pdfDoc) return;

    const scrollLeft = viewport.scrollLeft;
    const scrollTop = viewport.scrollTop;
    const clientWidth = viewport.clientWidth;
    const clientHeight = viewport.clientHeight;

    const offsetX = stage.offsetLeft;
    const offsetY = stage.offsetTop;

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

  function setZoom(z) {{
    currentZoom = z;
    renderPDFPage(z, true);
  }}

  // Self-healing PDF URL resolver
  let pdfUrl = "../normalized/sample_normalized.pdf";
  if (window.location.pathname === "/review") {{
    pdfUrl = "/output/normalized/sample_normalized.pdf";
  }}

  if (pdfjsLib) {{
    pdfjsLib.getDocument(pdfUrl).promise.then(pdf => {{
      pdfDoc = pdf;
      renderPDFPage(currentZoom);
    }}).catch(err => {{
      console.error("Error loading PDF:", err);
    }});
  }}

  viewport.addEventListener("scroll", handleScroll);
  window.addEventListener("resize", handleScroll);

  document.getElementById("toggleHigh").addEventListener("change", e => {{
    body.classList.toggle("hide-high", !e.target.checked);
  }});

  document.getElementById("toggleMedium").addEventListener("change", e => {{
    body.classList.toggle("hide-medium", !e.target.checked);
  }});

  document.getElementById("toggleLow").addEventListener("change", e => {{
    body.classList.toggle("show-low", e.target.checked);
  }});

  function row(label, value) {{
    return `<div class="metric"><strong>${{label}}</strong><span>${{value || ""}}</span></div>`;
  }}

  let selected = null;

  document.querySelectorAll(".box").forEach(el => {{
    el.addEventListener("click", evt => {{
      evt.stopPropagation();

      if (selected) selected.classList.remove("selected");
      selected = el;
      selected.classList.add("selected");

      const d = el.dataset;
      const predClass = "pred-" + d.predicted;

      details.style.display = "block";
      details.innerHTML = `
        <h3>#${{d.index}} <span class="${{predClass}}">${{d.predicted.toUpperCase()}}</span></h3>
        ${{row("Text", d.text)}}
        ${{row("Reason", d.reason)}}
        ${{row("Current old level", d.current)}}
        ${{row("Bands", d.bands)}}
        ${{row("Band score", d.bandscore)}}
        ${{row("Shape score", d.shapescore)}}
        ${{row("Raster color core", d.rastercore)}}
        ${{row("Core damage", d.coredamage)}}
        ${{row("Raster color contact", d.rastercontact)}}
        ${{row("Contact score", d.contactscore)}}
        ${{row("Contact lines", d.contactlines)}}
        ${{row("Contact curves", d.contactcurves)}}
        ${{row("Contact colored lines", d.contactcoloredlines)}}
        ${{row("Contact colored curves", d.contactcoloredcurves)}}
      `;
    }});
  }});

  document.addEventListener("click", () => {{
    if (selected) selected.classList.remove("selected");
    selected = null;
    details.style.display = "none";
  }});
</script>
</body>
</html>
'''

    OUT_HTML.write_text(html_doc, encoding="utf-8")

    print("Written:", OUT_HTML)
    print("Open with:")
    print(f"open {OUT_HTML}")


if __name__ == "__main__":
    main()
