"""Overview 3D skyline — "Where the money is at risk" (v14).

A small three.js scene that sits on the Overview page directly under
the four headline numbers: one building per department, building
height = that department's forecast replacement dollars at risk
(the same figures :func:`dashboard_lib.board.board_numbers` puts in
its top-departments table — the data comes from
:func:`dashboard_lib.board.skyline_data`, same module, same inputs,
same arithmetic), building colour = its leaving rate (the app's
blue family, deepening as the rate rises), with the single
worst-rate department in the highlight orange.

Why it is built the way it is (the 3D Web Experiences discipline):

  * **Self-contained frame.** Like the v11 ECharts documents, the
    scene renders through ``components.v1.html`` at an explicit
    pixel height: streamlit-echarts sized its iframe from a hidden
    tab's collapsed container and never recovered, and the Board
    tab's neighbours proved the declared-height frame is the
    reliable path.
  * **Tiny footprint.** No model files at all — the buildings are
    plain boxes generated from the numbers, one shared geometry,
    one material each, plus a shared-geometry dark edge outline
    per building so neighbouring shades stay separated: two draw
    calls per department plus the ground disc and grid (42 in
    total at the largest tenant), far inside any frame budget.
    Colours come from a wide-spread sequential palette (light
    steel blue to deep navy, sampled across the tenant's own rate
    range), so adjacent buildings differ visibly; the legend
    names and figures carry the meaning as well as the colour.
    three.js
    itself is the only download, from a pinned CDN build
    (0.160.0, ES module via importmap — the UMD builds were
    removed from three.js after r160, and the module build's
    default sRGB output renders the palette hexes exactly as the
    CSS colours elsewhere in the app).
  * **Performance caps.** ``pixelRatio = min(devicePixelRatio, 2)``,
    one directional light + ambient, NO shadow maps, and the
    render loop pauses while the frame is off-screen
    (IntersectionObserver). Animation runs on delta time from a
    clamped clock, per the skill's loop pattern.
  * **Motion with an off-switch.** The turntable rotates slowly on
    its own (no buttons, no controls) and the buildings rise from
    the ground over ~1s on first load. A visitor with
    ``prefers-reduced-motion`` gets the finished scene, static.
  * **Graceful fallback.** The fallback line is in the document
    from the start and is only hidden once the scene has drawn its
    first frame — if WebGL is unavailable, the CDN is blocked, or
    anything else fails, the line stays and nothing breaks.

Labels: the five tallest buildings are named in a small legend
under the scene, in height order, each with its colour chip and
its dollars at risk. (Canvas-sprite labels were the alternative;
at this scene scale, with department names as long as "Health,
Safety & Environment", sprites over a rotating scene risk exactly
the overlapping mush the v12 count-up fix removed. The legend is
readable by construction.)
"""
from __future__ import annotations

import html as _html
import json as _json

import streamlit.components.v1 as components

from .config import CHART_HIGHLIGHT

# Pinned three.js build (ES module). Verified serving on jsdelivr
# (HTTP 200, application/javascript) and loadable — imported in
# Node during the v14 build checks: REVISION '160', with every
# class this scene uses present.
THREE_CDN = (
    "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
)

# Total frame height; the scene canvas takes the rest above the
# legend strip.
SKYLINE_HEIGHT_PX = 430
_LEGEND_PX = 78

FALLBACK_LINE = (
    "The 3D view could not load on this device — the same numbers "
    "are in the table below."
)

# Building heights, in scene units: the tallest department stands
# this tall, every other building is proportional (height IS the
# dollars), with a small floor so no department vanishes.
MAX_HEIGHT_UNITS = 9.0
MIN_HEIGHT_UNITS = 0.5

# The blue family for the leaving-rate colour scale: a wide-spread
# sequential palette running from light steel blue to deep navy, so
# neighbouring buildings read as clearly different shades instead of
# blending into one block of mid-blue. Every stop keeps
# blue > green > red, so each stays unmistakably in the app's blue
# family (and clear of the single orange highlight).
SKYLINE_STOPS = (
    (0xD9, 0xE8, 0xFA),  # light steel blue
    (0xA9, 0xC6, 0xEE),
    (0x79, 0xA6, 0xE0),
    (0x4E, 0x86, 0xCC),
    (0x2F, 0x68, 0xB4),
    (0x1F, 0x4E, 0x8C),
    (0x14, 0x37, 0x63),
    (0x0A, 0x25, 0x47),  # deep navy
)

# Edge outline colour for every building: a near-black navy that
# separates each box from its neighbours at any palette step.
EDGE_COLOR = "#10243E"


def _lerp_stop(pos: float) -> tuple[int, int, int]:
    """The palette colour at ``pos`` in [0, 1] across SKYLINE_STOPS."""
    pos = min(max(pos, 0.0), 1.0) * (len(SKYLINE_STOPS) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(SKYLINE_STOPS) - 1)
    frac = pos - lo
    return tuple(
        round(a + (b - a) * frac)
        for a, b in zip(SKYLINE_STOPS[lo], SKYLINE_STOPS[hi])
    )


def skyline_palette(n: int) -> list[str]:
    """``n`` evenly spread building colours, lightest to deepest.

    The stops the rate scale samples from — with ``n`` at or above
    the stop count the returned colours are all clearly distinct
    shades, never neighbouring steps of one narrow gradient.
    """
    if n <= 0:
        return []
    if n == 1:
        return ["#%02X%02X%02X" % _lerp_stop(0.5)]
    return ["#%02X%02X%02X" % _lerp_stop(i / (n - 1))
            for i in range(n)]


def _rate_color(rate: float, max_rate: float,
                min_rate: float = 0.0) -> str:
    """One department's blue, deepened by its leaving rate.

    The rate is spread across the tenant's own observed range
    (``min_rate`` → lightest steel blue, ``max_rate`` → deep navy)
    and sampled through the full multi-stop palette, so the shades
    in one scene use the whole light-to-dark range and adjacent
    buildings differ visibly.
    """
    if max_rate <= min_rate:
        t = 0.0
    else:
        t = min(max((rate - min_rate) / (max_rate - min_rate), 0.0), 1.0)
    return "#%02X%02X%02X" % _lerp_stop(t)


def prepare_buildings(data: list[dict]) -> list[dict]:
    """Add scene-ready fields to :func:`board.skyline_data` rows.

    Input rows carry ``name`` / ``dollars`` / ``rate`` (leaving rate
    as a fraction), ordered tallest-first. Each output row adds:

    * ``height`` — scene units, proportional to the dollars;
    * ``color`` — the rate blue, or the highlight orange for the
      single worst-rate department;
    * ``worst`` — True only for that one department.
    """
    if not data:
        return []
    max_dollars = max(b["dollars"] for b in data)
    max_rate = max(b["rate"] for b in data)
    min_rate = min(b["rate"] for b in data)
    # max() keeps the first maximal row, so a tie still names a
    # single worst department (the taller one, in input order).
    worst_idx = max(range(len(data)), key=lambda i: data[i]["rate"])
    out = []
    for i, b in enumerate(data):
        worst = i == worst_idx
        out.append({
            **b,
            "height": max(
                MIN_HEIGHT_UNITS,
                MAX_HEIGHT_UNITS * b["dollars"] / max_dollars
                if max_dollars > 0 else MIN_HEIGHT_UNITS,
            ),
            "color": (CHART_HIGHLIGHT if worst
                      else _rate_color(b["rate"], max_rate, min_rate)),
            "worst": worst,
        })
    return out


def _legend_html(buildings: list[dict]) -> str:
    """The five tallest buildings, named, in height order."""
    items = "".join(
        f'<span class="item"><span class="chip" '
        f'style="background:{b["color"]}"></span>'
        f'{i}. {_html.escape(b["name"])} — ${b["dollars"]:,.0f} '
        f'at risk</span>'
        for i, b in enumerate(buildings[:5], 1)
    )
    return (
        '<div class="legend"><span class="legend-title">Tallest '
        f'buildings, in order:</span> {items}</div>'
    )


def skyline_document(buildings: list[dict],
                     height_px: int = SKYLINE_HEIGHT_PX) -> str:
    """One self-contained HTML document drawing the skyline.

    Kept separate from :func:`skyline_html` so the tests can assert
    on the exact document (CDN, importmap, reduced-motion check,
    fallback line, legend) without rendering anything. The building
    payload is inlined as JSON; the scene script is a three.js ES
    module fed by an importmap pointing at the pinned build.
    """
    height_px = int(height_px)
    scene_px = height_px - _LEGEND_PX
    payload = _json.dumps([
        {"name": b["name"], "h": round(float(b["height"]), 3),
         "c": b["color"], "people": int(b.get("people", 0)),
         "left": int(b.get("left", 0)),
         "pct": round(float(b["rate"]) * 100, 1),
         "dollars": round(float(b["dollars"]), 0)}
        for b in buildings
    ]).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; }}
  body {{ font-family: "Source Sans Pro", sans-serif; color: #31333F; }}
  #scene {{ position: relative; width: 100%; height: {scene_px}px; }}
  #scene canvas {{ display: block; }}
  #popup {{ position: absolute; top: 10px; left: 10px; z-index: 5;
           display: none; background: #FFFFFF;
           border: 1px solid #10243E; border-left: 6px solid #1F6FD6;
           border-radius: 10px; padding: 10px 36px 10px 12px;
           font-size: 0.9rem; line-height: 1.45; color: #10243E;
           box-shadow: 0 6px 18px rgba(16,36,62,.25);
           max-width: 78%; }}
  #popup .p-title {{ font-weight: 700; font-size: 1rem;
                    margin-bottom: 2px; }}
  #popup-close {{ position: absolute; top: 2px; right: 6px;
                 background: none; border: none; cursor: pointer;
                 font-size: 17px; font-weight: 700;
                 color: #10243E; padding: 2px 4px; }}
  #fallback {{ position: absolute; inset: 0; display: flex;
              align-items: center; justify-content: center;
              text-align: center; padding: 0 24px;
              font-size: 0.95rem; }}
  .legend {{ padding: 8px 2px 0 2px; font-size: 0.82rem;
            line-height: 1.9; color: #10243E; }}
  .legend-title {{ font-weight: 600; }}
  .legend .item {{ white-space: nowrap; margin-right: 14px; }}
  .legend .chip {{ display: inline-block; width: 10px; height: 10px;
                  border-radius: 2px; margin-right: 5px;
                  border: 1px solid #10243E; }}
</style>
<script type="importmap">
{{"imports": {{"three": "{THREE_CDN}"}}}}
</script>
</head>
<body>
<div id="scene">
  <div id="fallback">{FALLBACK_LINE}</div>
  <div id="popup" role="dialog" aria-label="Department figures">
    <button id="popup-close" type="button"
            aria-label="Close department figures">&times;</button>
    <div class="p-title" id="popup-title"></div>
    <div id="popup-body"></div>
  </div>
</div>
{_legend_html(buildings)}
<script type="module">
import * as THREE from 'three';

var DATA = {payload};
var BOX = document.getElementById('scene');
var FALLBACK = document.getElementById('fallback');
var REDUCED = !!(window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches);

try {{ init(); }} catch (e) {{ /* the fallback line stays visible */ }}

function init() {{
  var renderer = new THREE.WebGLRenderer({{antialias: true, alpha: true}});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(BOX.clientWidth, BOX.clientHeight);
  renderer.setClearColor(0x000000, 0);
  BOX.appendChild(renderer.domElement);

  var scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.85));
  var sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(10, 16, 8);
  scene.add(sun);
  // Rim light from behind-left: catches the buildings' back edges
  // so each box separates from its neighbours and the ground.
  var rim = new THREE.DirectionalLight(0xDCE9FA, 0.7);
  rim.position.set(-12, 8, -10);
  scene.add(rim);

  var n = DATA.length;
  var cols = Math.ceil(Math.sqrt(n));
  var rows = Math.ceil(n / cols);
  var SPACING = 2.35;
  var extent = Math.max(cols, rows) * SPACING;

  var world = new THREE.Group();
  scene.add(world);

  var ground = new THREE.Mesh(
    new THREE.CircleGeometry(extent / 2 + 1.6, 48),
    new THREE.MeshLambertMaterial({{color: 0xEAF0F8}}));
  ground.rotation.x = -Math.PI / 2;
  world.add(ground);
  var grid = new THREE.PolarGridHelper(
    extent / 2 + 1.6, 12, 5, 48, 0xB9CFEF, 0xD7E3F4);
  grid.position.y = 0.02;
  grid.material.transparent = true;
  grid.material.opacity = 0.55;
  world.add(grid);

  // One shared unit box, base at y=0 so scaling y grows the
  // building out of the ground; one material per building (its
  // colour), plus one shared edge outline per building (a thin
  // dark-navy EdgesGeometry line cage, added as a child so it
  // inherits the building's rise) so neighbouring shades never
  // blend into one block. Draw calls: two per building (box +
  // edges; at most 20 buildings, so at most 40), plus ground
  // and grid — 42 in total at the largest tenant.
  var geo = new THREE.BoxGeometry(1.5, 1, 1.5);
  geo.translate(0, 0.5, 0);
  var edgeGeo = new THREE.EdgesGeometry(geo);
  var edgeMat = new THREE.LineBasicMaterial({{color: 0x10243E}});
  var buildings = [];
  var materials = [];
  for (var i = 0; i < n; i++) {{
    var row = Math.floor(i / cols);
    var inRow = Math.min(cols, n - row * cols);
    var col = i - row * cols;
    var mat = new THREE.MeshLambertMaterial(
      {{color: new THREE.Color(DATA[i].c)}});
    var mesh = new THREE.Mesh(geo, mat);
    mesh.add(new THREE.LineSegments(edgeGeo, edgeMat));
    mesh.position.set(
      (col - (inRow - 1) / 2) * SPACING, 0,
      (row - (rows - 1) / 2) * SPACING);
    mesh.scale.y = REDUCED ? DATA[i].h : 0.001;
    mesh.userData.index = i;
    world.add(mesh);
    buildings.push(mesh);
    materials.push(mat);
  }}

  // Clicking / tapping a building opens the popup panel with
  // that department's figures (people, share who left, dollars
  // at risk); hovering lifts the building's colour. Raycasting
  // runs against the building meshes only. While the popup is
  // open the turntable pauses, so the panel's building stays
  // put; the X (or a click on empty sky) closes it.
  var POPUP = document.getElementById('popup');
  var POPUP_TITLE = document.getElementById('popup-title');
  var POPUP_BODY = document.getElementById('popup-body');
  var popupOpen = false;
  var hovered = -1;
  var raycaster = new THREE.Raycaster();
  function pickBuilding(ev) {{
    var rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return -1;
    var nd = new THREE.Vector2(
      ((ev.clientX - rect.left) / rect.width) * 2 - 1,
      -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(nd, camera);
    // recursive MUST stay false: every building carries an
    // edge-cage LineSegments child, and with the default
    // recursive raycast the nearest "hit" is usually one of
    // those cages — which has no userData.index, so the pick
    // came back undefined and the popup never opened (the
    // scene's original live defect, on top of the click
    // jitter below). Meshes only, please.
    var hits = raycaster.intersectObjects(buildings, false);
    return hits.length ? hits[0].object.userData.index : -1;
  }}
  function money(v) {{
    return '$' + Math.round(v).toLocaleString('en-US');
  }}
  function showPopup(i) {{
    var d = DATA[i];
    POPUP_TITLE.textContent = d.name;
    POPUP_BODY.innerHTML =
      d.people.toLocaleString('en-US') + ' people<br>' +
      d.left.toLocaleString('en-US') + ' left — ' +
      d.pct.toFixed(1) + '% of its people<br>' +
      money(d.dollars) + ' of replacement money at risk';
    POPUP.style.display = 'block';
    popupOpen = true;
  }}
  function hidePopup() {{
    POPUP.style.display = 'none';
    popupOpen = false;
  }}
  document.getElementById('popup-close')
    .addEventListener('click', function (ev) {{
      ev.stopPropagation();
      hidePopup();
      if (REDUCED) renderer.render(scene, camera);
    }});
  renderer.domElement.addEventListener('pointermove',
    function (ev) {{
      hovered = pickBuilding(ev);
      renderer.domElement.style.cursor = hovered >= 0 ? 'pointer' : '';
      for (var i = 0; i < n; i++) {{
        materials[i].emissive.copy(materials[i].color);
        materials[i].emissive.multiplyScalar(i === hovered ? 0.45 : 0.0);
      }}
      if (REDUCED) renderer.render(scene, camera);
    }});
  renderer.domElement.addEventListener('pointerleave', function () {{
    hovered = -1;
    renderer.domElement.style.cursor = '';
    materials.forEach(function (m) {{ m.emissive.multiplyScalar(0); }});
    if (REDUCED) renderer.render(scene, camera);
  }});
  // Drag-rotate (Motion Advanced gestures pattern): dragging
  // turns the skyline by hand. The turntable pauses while
  // dragging and for three seconds after, then resumes —
  // interruption without a fight (Animate skill). A drag is
  // not a click — but a click is not a drag either: a press
  // whose pointer stays within CLICK_TOLERANCE_PX of where it
  // landed is a click, however much it jitters on the way
  // (real clicks drift by a few pixels; the first version of
  // this scene treated any 1px move as a drag and swallowed
  // the click, so the popup never opened for a human hand —
  // only the rig's pixel-perfect clicks got through). The
  // popup therefore opens on pointerup, for presses that
  // stayed inside the tolerance; a genuine drag rotates and
  // opens nothing.
  var CLICK_TOLERANCE_PX = 6;
  var dragging = false;
  var dragMoved = false;
  var dragLastX = 0;
  var dragStartX = 0;
  var dragStartY = 0;
  var rotateResumeAt = 0;
  renderer.domElement.addEventListener('pointerdown', function (ev) {{
    dragging = true;
    dragMoved = false;
    dragLastX = ev.clientX;
    dragStartX = ev.clientX;
    dragStartY = ev.clientY;
  }});
  renderer.domElement.addEventListener('pointermove', function (ev) {{
    if (!dragging) return;
    var dx = ev.clientX - dragLastX;
    dragLastX = ev.clientX;
    if (Math.hypot(ev.clientX - dragStartX,
                   ev.clientY - dragStartY) > CLICK_TOLERANCE_PX) {{
      dragMoved = true;
    }}
    if (dragMoved) {{
      world.rotation.y += dx * 0.005;
      if (REDUCED) renderer.render(scene, camera);
    }}
  }});
  function endDrag(ev, cancelled) {{
    if (!dragging) return;
    dragging = false;
    rotateResumeAt = Date.now() + 3000;
    var wasDrag = dragMoved;
    dragMoved = false;
    if (!cancelled && ev && !wasDrag) {{
      var i = pickBuilding(ev);
      if (i >= 0) {{ showPopup(i); }}
      else {{ hidePopup(); }}
      if (REDUCED) renderer.render(scene, camera);
    }}
  }}
  renderer.domElement.addEventListener('pointerup',
    function (ev) {{ endDrag(ev, false); }});
  window.addEventListener('pointerup',
    function (ev) {{ endDrag(ev, false); }});
  renderer.domElement.addEventListener('pointercancel',
    function () {{ endDrag(null, true); }});

  var camera = new THREE.PerspectiveCamera(
    40, BOX.clientWidth / BOX.clientHeight, 0.1, 300);
  var dist = extent * 1.08 + 5.5;
  camera.position.set(dist * 0.78, dist * 0.62, dist * 0.78);
  camera.lookAt(0, 2.4, 0);

  // Pause rendering while the frame is off-screen.
  var visible = true;
  if ('IntersectionObserver' in window) {{
    new IntersectionObserver(function (entries) {{
      visible = entries[0].isIntersecting;
    }}, {{threshold: 0.02}}).observe(BOX);
  }}

  window.addEventListener('resize', function () {{
    var w = BOX.clientWidth, h = BOX.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    if (REDUCED) renderer.render(scene, camera);
  }});

  var clock = new THREE.Clock();
  var elapsed = 0;
  var firstFrame = true;
  function tick() {{
    requestAnimationFrame(tick);
    var dt = Math.min(clock.getDelta(), 0.05);  // clamp tab-switch spikes
    if (!visible) return;
    elapsed += dt;
    if (!popupOpen && !dragging && Date.now() >= rotateResumeAt) {{
      world.rotation.y += dt * 0.1;  // one slow turn, ~a minute a lap
    }}
    for (var i = 0; i < n; i++) {{
      var p = Math.min(Math.max((elapsed - i * 0.045) / 1.0, 0), 1);
      var e = 1 - Math.pow(1 - p, 3);  // ease-out rise, ~1s each
      buildings[i].scale.y = Math.max(0.001, DATA[i].h * e);
    }}
    renderer.render(scene, camera);
    if (firstFrame) {{
      firstFrame = false;
      FALLBACK.style.display = 'none';  // the scene is really up
    }}
  }}
  if (REDUCED) {{
    renderer.render(scene, camera);
    FALLBACK.style.display = 'none';
  }} else {{
    tick();
  }}
}}
</script>
</body>
</html>"""


def skyline_html(buildings: list[dict]) -> None:
    """Render the skyline through a self-sizing frame.

    Same reasoning as :func:`dashboard_lib.ui.echarts_html`: the
    declared pixel height holds whatever the tab's visibility, so
    the scene measures a real container at mount and draws
    immediately.
    """
    components.html(
        skyline_document(buildings),
        height=SKYLINE_HEIGHT_PX,
    )
