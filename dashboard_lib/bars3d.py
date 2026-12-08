"""3D forms of the two big bar charts (v15).

Melissa's scope, chosen explicitly: 3D only for the big bar
charts — the Overview department bar race and the Board View
yearly trend. Everything else (the skyline, the Survival curves,
the reasons panels, every other chart) keeps its existing form.

Both scenes follow the discipline the Board skyline proved live
(see :mod:`dashboard_lib.skyline` and the 3D Web Experiences
skill): a self-contained ``components.v1.html`` document at an
explicit pixel height, the pinned three.js 0.160.0 ES-module build
via importmap from jsdelivr, ``pixelRatio`` capped at 2, one
directional + ambient light, NO shadow maps, a delta-time loop
from a clamped clock, rendering paused while the frame is
measured size-less or off-screen, and a fallback line that is
in the document from the start and is only hidden once the scene
has drawn a first frame at a real size.

Two traps the first live deployment fell into, and the rules
that now guard them:

  * ``prefers-reduced-motion`` calms a scene (no rise, no
    easing, no colour fade) but never freezes it: the years
    still step, swapping instantly on a slower beat. A stepped
    data chart parked on its final frame reads as broken, and
    an environment that reports reduced motion unasked (an OS
    setting, an emulation profile) must not be able to kill
    the chart outright — v15's trend did exactly that.
  * The frame can mount inside a tab that is not showing yet,
    where its container measures zero. Fitting the camera then
    leaves it at the origin staring at the floor slab, and one
    such frame is enough to hide the fallback and strand the
    scene. So: no fitting, no drawing, no time passing until
    the container has a real size — re-measured on every tick
    and on every ResizeObserver signal, never trusted to a
    one-off observer state.
  * A payload key mismatch is silent and total (the round-2
    live failure): the race payload emits ``max_value`` but the
    scene read ``DATA.maxValue`` — ``undefined`` — so every
    bar height came out NaN, every bar's matrix went NaN, and
    the GPU discarded every bar while the payload-independent
    floor slab and the pure-DOM readout cycled on, looking
    almost healthy. The trend survived only because it derives
    its maximum in JS from a key that does match. So: every
    payload-derived number passes a finite check before it
    reaches a scale, a position or the camera math (a bad
    value falls back to a safe default and never poisons the
    scene); the camera is fitted from the bars' actual
    bounding box, asserted finite in code; and after the
    first sized frame the bars' box is tested against the
    camera frustum — if no bar can be on screen, the fallback
    line comes back instead of an empty stage. The figures
    suite pins the key contract itself: every ``DATA.<key>``
    the scene reads must exist in the payload it is fed.

Data paths — reused, not recomputed:

  * The race is fed by :func:`dashboard_lib.overview.
    cumulative_department_leavers`, the exact wide frame the
    ECharts race chart consumed (cumulative leavers per
    department, by exit year). :func:`race_payload` only re-shapes
    it: per year, the departments in that year's running order
    (count descending, department name as the stable tiebreak —
    the same ordering rule ``_department_echarts_options`` used)
    and each department's count.
  * The trend columns are fed by the ``trend`` frame
    :func:`dashboard_lib.board.board_numbers` builds from
    :func:`dashboard_lib.board.yearly_turnover` — the exact frame
    behind ``_trend_echarts_options``. :func:`trend_payload` only
    picks the year / turnover-percent / leavers-count columns out
    of it.

The figures test-suite asserts both payloads equal the ECharts
options' values, per tenant, per year, so the 3D forms cannot
drift from the charts they replace.
"""
from __future__ import annotations

import html as _html
import json as _json

import pandas as pd
import streamlit.components.v1 as components

from .config import CHART_ACCENT, CHART_HIGHLIGHT
from .skyline import THREE_CDN

# Frame heights: the Overview race keeps the 560px its ECharts
# form had; the Board trend grows from 420px to 480px to hold its
# readout + legend inside the same declared frame (the task's
# ~480–560px band for the charts being replaced).
RACE_HEIGHT_PX = 560
TREND_HEIGHT_PX = 480

_RACE_READOUT_PX = 76
_RACE_LEGEND_PX = 116
_TREND_READOUT_PX = 66
_TREND_LEGEND_PX = 50

# Fallback lines: each names where the same numbers live, which
# differs per page — the Overview table sits BELOW its chart, the
# Board trend table sits ABOVE its chart.
RACE_FALLBACK_LINE = (
    "The 3D chart could not load on this device — the same numbers "
    "are in the table below."
)
TREND_FALLBACK_LINE = (
    "The 3D chart could not load on this device — the same numbers "
    "are in the table above."
)

# Scene geometry, in three.js units.
_RACE_MAX_HEIGHT = 7.0
_TREND_MAX_HEIGHT = 6.5


# ---------------------------------------------------------------------------
# Payloads (pure re-shapes of the existing charts' data paths)
# ---------------------------------------------------------------------------

def race_payload(cum: pd.DataFrame) -> dict:
    """The department race as scene data, from the ECharts frame.

    ``cum`` is :func:`cumulative_department_leavers`' wide frame
    (one row per department, one column per exit year, cumulative
    leavers). Returns the years, the department list, and one frame
    per year: that year's running order (count descending, name
    tiebreak — the ordering ``_department_echarts_options``
    applied), every department's count that year, and the year's
    leader (first in the order) with its count.
    """
    years = [int(y) for y in cum.columns]
    departments = [str(d) for d in cum.index]
    frames = []
    for year in years:
        order = sorted(
            departments,
            key=lambda d: (-float(cum.loc[d, year]), str(d)),
        )
        values = {d: int(cum.loc[d, year]) for d in departments}
        frames.append({
            "year": year,
            "order": order,
            "values": values,
            "leader": order[0],
            "leader_value": values[order[0]],
        })
    return {
        "years": years,
        "departments": departments,
        "frames": frames,
        "max_value": max(
            max(f["values"].values()) for f in frames),
    }


def trend_payload(trend: pd.DataFrame) -> list[dict]:
    """The Board trend as scene data, from the yearly_turnover frame.

    One row per year: the year, its turnover percent (the
    ``Turnover`` column — the exact series the ECharts trend
    plotted) and its leaver count (``Left during the year``).
    """
    return [
        {
            "year": int(row["Year"]),
            "pct": float(row["Turnover"]),
            "count": int(row["Left during the year"]),
        }
        for _, row in trend.iterrows()
    ]


def _payload_json(payload) -> str:
    """Inline a payload as JSON, safe inside a <script> block."""
    return _json.dumps(payload).replace("</", "<\\/")


# ---------------------------------------------------------------------------
# Overview department race — 3D
# ---------------------------------------------------------------------------

def _race_readout_html(frame: dict) -> str:
    """The big year + leader line, pre-filled with a year's values
    (the final year at build time — what a no-JavaScript or
    reduced-motion visitor keeps)."""
    return (
        f'<div id="year">{frame["year"]}</div>'
        f'<div id="leader">{_html.escape(frame["leader"])}: '
        f'{frame["leader_value"]} left</div>'
    )


def _race_legend_html(frame: dict) -> str:
    """Every department in the frame's running order, with counts —
    pre-filled for the final year; the scene script rebuilds it on
    every year step. This is the chart's label layer: with 20 bars
    and names as long as "Health, Safety & Environment", in-scene
    text would overlap; the legend (the skyline's chosen approach)
    stays readable, and the leader is also named in the readout."""
    items = "".join(
        f'<span class="item">{i}. {_html.escape(name)} · '
        f'{frame["values"][name]} left</span>'
        for i, name in enumerate(frame["order"], 1)
    )
    return f'<div id="legend">{items}</div>'


def race_document(cum: pd.DataFrame,
                  height_px: int = RACE_HEIGHT_PX) -> str:
    """One self-contained HTML document drawing the 3D race.

    Kept separate from :func:`race_html` so the tests can assert on
    the exact document (payload values, CDN, reduced-motion check,
    fallback line) without rendering anything.

    Scene: one box per department standing in a row on a ground
    plane, camera fixed at a slight angle (NO rotation — the bars
    must stay readable). Heights animate between years and the
    bars re-sort left-to-right into each year's running order with
    eased position swaps; the year's biggest bar is orange, the
    rest the app blue. Years advance and loop on their own — no
    buttons, no slider. The scene opens on the final year (every
    department's totals, as the ECharts timeline did) and cycles
    from there. Draw calls: one per department + the ground = 21
    at Meridian, 11 at Harborview.
    """
    payload = race_payload(cum)
    height_px = int(height_px)
    scene_px = height_px - _RACE_READOUT_PX - _RACE_LEGEND_PX
    final = payload["frames"][-1]
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; }}
  body {{ font-family: "Source Sans Pro", sans-serif; color: #31333F; }}
  #readout {{ height: {_RACE_READOUT_PX}px; padding: 2px 2px 0 2px; }}
  #year {{ font-size: 30px; font-weight: 700; color: {CHART_ACCENT};
          line-height: 1.15; }}
  #leader {{ font-size: 1rem; font-weight: 600; margin-top: 2px; }}
  #scene {{ position: relative; width: 100%; height: {scene_px}px; }}
  #scene canvas {{ display: block; }}
  #fallback {{ position: absolute; inset: 0; display: flex;
              align-items: center; justify-content: center;
              text-align: center; padding: 0 24px;
              font-size: 0.95rem; }}
  #legend {{ padding: 6px 2px 0 2px; font-size: 0.82rem;
            line-height: 1.9; }}
  #legend .item {{ white-space: nowrap; margin-right: 14px; }}
</style>
<script type="importmap">
{{"imports": {{"three": "{THREE_CDN}"}}}}
</script>
</head>
<body>
<div id="readout">{_race_readout_html(final)}</div>
<div id="scene">
  <div id="fallback">{RACE_FALLBACK_LINE}</div>
</div>
{_race_legend_html(final)}
<script type="module">
import * as THREE from 'three';

var DATA = {_payload_json(payload)};
var BOX = document.getElementById('scene');
var FALLBACK = document.getElementById('fallback');
var YEAR_EL = document.getElementById('year');
var LEADER_EL = document.getElementById('leader');
var LEGEND_EL = document.getElementById('legend');
var REDUCED = !!(window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches);
var BLUE = new THREE.Color('{CHART_ACCENT}');
var ORANGE = new THREE.Color('{CHART_HIGHLIGHT}');

// Finite guard (see the module docstring): a payload-derived
// number that is missing or non-finite must fall back to a
// safe default, never poison a scale, a position or the
// camera math with NaN. MAXV is the payload's own maximum —
// the key is max_value, exactly as race_payload emits it.
function finiteOr(v, fallback) {{
  var num = Number(v);
  return isFinite(num) ? num : fallback;
}}
var MAXV = finiteOr(DATA.max_value, 0);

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

  var names = DATA.departments;
  var n = names.length;
  var frames = DATA.frames;
  var last = frames.length - 1;
  var SPACING = 1.9;
  var TOTAL_W = n * SPACING;
  var MAXH = {_RACE_MAX_HEIGHT};

  var ground = new THREE.Mesh(
    new THREE.PlaneGeometry(TOTAL_W + 6, 9),
    new THREE.MeshLambertMaterial({{color: 0xEAF0F8}}));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.02;
  scene.add(ground);

  function heightFor(v) {{
    if (!(MAXV > 0)) return 0.05;
    var h = MAXH * finiteOr(v, 0) / MAXV;
    return isFinite(h) ? Math.max(0.05, h) : 0.05;
  }}
  function slotX(slot) {{ return (slot - (n - 1) / 2) * SPACING; }}

  // One shared unit box, base at y=0 so scaling y grows the bar
  // out of the ground; one material per bar (its colour lerps
  // between blue and the leader's orange).
  var geo = new THREE.BoxGeometry(1.35, 1, 1.35);
  geo.translate(0, 0.5, 0);
  var bars = {{}};
  names.forEach(function (name) {{
    var mat = new THREE.MeshLambertMaterial({{color: BLUE.clone()}});
    var mesh = new THREE.Mesh(geo, mat);
    scene.add(mesh);
    bars[name] = {{mesh: mesh, mat: mat, x: 0, h: 0.001}};
  }});

  // The bars' bounding box at their final-frame extents,
  // computed once below (after the first placement): the
  // camera is fitted FROM it, and the frustum check tests
  // against it — never from payload numbers alone.
  var barBox = null;
  var camera = new THREE.PerspectiveCamera(38, 1, 0.1, 400);
  function fitCamera() {{
    var w = BOX.clientWidth, h = BOX.clientHeight;
    if (!w || !h) return false;
    camera.aspect = w / h;
    var halfTan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    var need = (TOTAL_W / 2 + 1.2) / (halfTan * camera.aspect);
    var tx = 0, ty = 2.1, tz = 0;
    if (barBox) {{
      var size = barBox.getSize(new THREE.Vector3());
      var centre = barBox.getCenter(new THREE.Vector3());
      need = Math.max(need,
        (size.x / 2 + 1.2) / (halfTan * camera.aspect),
        (size.y / 2 + 1.8) / halfTan);
      tx = centre.x; ty = centre.y; tz = centre.z;
    }}
    var dist = Math.max(need, 13);
    camera.position.set(tx + dist * 0.16, ty + dist * 0.42,
                        tz + dist * 0.89);
    camera.lookAt(tx, ty, tz);
    camera.updateProjectionMatrix();
    return true;
  }}

  function setFrameText(fi) {{
    var f = frames[fi];
    YEAR_EL.textContent = String(f.year);
    LEADER_EL.textContent = f.leader + ': ' + f.leader_value + ' left';
    LEGEND_EL.innerHTML = '';
    f.order.forEach(function (name, i) {{
      var s = document.createElement('span');
      s.className = 'item';
      s.textContent = (i + 1) + '. ' + name + ' · ' +
        f.values[name] + ' left';
      LEGEND_EL.appendChild(s);
    }});
  }}

  function targets(fi) {{
    var tx = {{}}, th = {{}};
    frames[fi].order.forEach(function (name, slot) {{
      tx[name] = slotX(slot);
      th[name] = heightFor(frames[fi].values[name]);
    }});
    return {{x: tx, h: th}};
  }}

  // Place every bar at a frame instantly (reduced motion / start).
  function place(fi) {{
    var t = targets(fi);
    names.forEach(function (name) {{
      bars[name].x = t.x[name];
      bars[name].h = t.h[name];
      bars[name].mat.color.copy(
        name === frames[fi].leader ? ORANGE : BLUE);
    }});
  }}

  var fi = last;
  var anim = null;      // {{t0, dur, fromX, fromH, toX, toH, delay}}
  var holdUntil = 0;
  var elapsed = 0;

  function startAnim(nfi, dur, delays) {{
    var t = targets(nfi);
    var fromX = {{}}, fromH = {{}};
    names.forEach(function (name) {{
      fromX[name] = bars[name].x;
      fromH[name] = bars[name].h;
    }});
    anim = {{t0: elapsed, dur: dur, fromX: fromX, fromH: fromH,
             toX: t.x, toH: t.h, delay: delays || {{}}}};
    fi = nfi;
    setFrameText(fi);
  }}

  function easeInOut(p) {{
    return p < 0.5 ? 4 * p * p * p
                   : 1 - Math.pow(-2 * p + 2, 3) / 2;
  }}

  // Size + on-screen gating (see the module docstring): the
  // container can measure zero at mount inside an unshown tab,
  // and no frame may draw — nor the fallback hide — until it
  // has a real size and the camera has been fitted to it. The
  // size is re-measured on every tick and on ResizeObserver
  // signals (a window resize alone does not reach every tab
  // switch), never trusted to one-off observer state.
  var lastW = 0, lastH = 0;
  var frustumChecked = false;
  function ensureSize() {{
    var w = BOX.clientWidth, h = BOX.clientHeight;
    if (!w || !h) return false;
    if (w !== lastW || h !== lastH) {{
      renderer.setSize(w, h);
      fitCamera();
      frustumChecked = false;  // re-test the new fit in tick
      lastW = w; lastH = h;
    }}
    return true;
  }}
  if ('ResizeObserver' in window) {{
    new ResizeObserver(function () {{ ensureSize(); }}).observe(BOX);
  }}
  window.addEventListener('resize', ensureSize);

  function onScreen() {{
    var r = BOX.getBoundingClientRect();
    return r.width > 0 && r.bottom > 0 &&
      r.top < (window.innerHeight || 0);
  }}

  // Post-fit frustum test: can any bar actually be on screen?
  function checkBarsVisible() {{
    if (!barBox) return true;
    camera.updateMatrixWorld();
    var frustum = new THREE.Frustum();
    frustum.setFromProjectionMatrix(new THREE.Matrix4()
      .multiplyMatrices(camera.projectionMatrix,
                        camera.matrixWorldInverse));
    return frustum.intersectsBox(barBox);
  }}

  function syncMeshes(lerpRate) {{
    names.forEach(function (name) {{
      var b = bars[name];
      b.mesh.position.x = finiteOr(b.x, 0);
      b.mesh.scale.y = Math.max(finiteOr(b.h, 0.05), 0.001);
      if (lerpRate >= 1) {{
        b.mat.color.copy(name === frames[fi].leader ? ORANGE : BLUE);
      }} else {{
        b.mat.color.lerp(name === frames[fi].leader ? ORANGE : BLUE,
                         lerpRate);
      }}
    }});
  }}

  // Place the final year and measure the bars as they will
  // actually stand — the bounding box the camera fit and the
  // frustum check both work from. (Cumulative counts peak in
  // the final year, so its box is the scene's full extent.)
  place(last);
  setFrameText(last);
  syncMeshes(1);
  scene.updateMatrixWorld(true);
  barBox = new THREE.Box3();
  names.forEach(function (name) {{
    barBox.expandByObject(bars[name].mesh);
  }});
  console.assert(names.length > 0, 'race: no bars were created');
  console.assert(!barBox.isEmpty() &&
    isFinite(barBox.min.x) && isFinite(barBox.max.x) &&
    isFinite(barBox.min.y) && isFinite(barBox.max.y),
    'race: the bars bounding box is not finite');

  // Calm mode (prefers-reduced-motion): the bars stand at the
  // final year and the years then step by instant swaps on a
  // slower beat (see tick) — calmed, never frozen. Full mode
  // opens with the rise below instead.
  var stepAt = 2.4;
  if (REDUCED) {{
    // Already standing at the final year (placed above).
  }} else {{
    // Opening move: bars start at the final year's slots, flat,
    // and rise into the final year's values with a small
    // stagger — the chart first appears complete, as the
    // timeline charts did.
    names.forEach(function (name) {{ bars[name].h = 0.001; }});
    var delays = {{}};
    frames[last].order.forEach(function (name, slot) {{
      delays[name] = slot * 0.045;
    }});
    startAnim(last, 0.95, delays);
    holdUntil = 0;  // set when the opening move lands
  }}

  var clock = new THREE.Clock();
  function tick() {{
    requestAnimationFrame(tick);
    var dt = Math.min(clock.getDelta(), 0.05);  // clamp tab-switch spikes
    if (!ensureSize() || !onScreen()) return;
    elapsed += dt;
    if (REDUCED) {{
      if (elapsed >= stepAt) {{
        fi = (fi + 1) % frames.length;
        place(fi);
        setFrameText(fi);
        stepAt = elapsed + 2.4;
      }}
      syncMeshes(1);
    }} else {{
      if (anim) {{
        var done = true;
        names.forEach(function (name) {{
          var p = (elapsed - anim.t0 - (anim.delay[name] || 0)) / anim.dur;
          if (p < 1) done = false;
          p = Math.min(Math.max(p, 0), 1);
          var e = easeInOut(p);
          bars[name].x = anim.fromX[name] +
            (anim.toX[name] - anim.fromX[name]) * e;
          bars[name].h = anim.fromH[name] +
            (anim.toH[name] - anim.fromH[name]) * e;
        }});
        if (done) {{ anim = null; holdUntil = elapsed + 1.05; }}
      }} else if (elapsed >= holdUntil) {{
        startAnim((fi + 1) % frames.length, 0.9, null);
      }}
      syncMeshes(1 - Math.exp(-dt * 5));
    }}
    renderer.render(scene, camera);
    if (!frustumChecked) {{
      frustumChecked = true;
      // The fallback hides only if a bar can actually be on
      // screen; if the bars' box misses the frustum entirely,
      // the fallback line comes back — a visible failure
      // beats an invisible one.
      FALLBACK.style.display = checkBarsVisible() ? 'none' : 'flex';
    }}
  }}
  tick();
}}
</script>
</body>
</html>"""


def race_html(cum: pd.DataFrame) -> None:
    """Render the 3D department race through a self-sizing frame
    (the declared height holds whatever the tab's visibility — the
    v11 lesson from the ECharts frames)."""
    components.html(race_document(cum), height=RACE_HEIGHT_PX)


# ---------------------------------------------------------------------------
# Board View trend — 3D columns
# ---------------------------------------------------------------------------

def _trend_readout_text(row: dict) -> str:
    """One year's readout line: "2025 — 5.0% left · 111 people"."""
    return (f"{row['year']} — {row['pct']:.1f}% left · "
            f"{row['count']} people")


def _trend_legend_html(rows: list[dict]) -> str:
    """Every year's line, always on show — so each column's exact
    percent and count are readable even mid-cycle, and in the
    reduced-motion still."""
    items = "".join(
        f'<span class="item">{_html.escape(_trend_readout_text(r))}'
        f'</span>'
        for r in rows
    )
    return f'<div id="legend">{items}</div>'


def _year_sprite_js() -> str:
    """JavaScript building one year label as a canvas sprite.

    A small canvas per column (five total) with the year drawn in
    the page's text colour, on a transparent plane standing in
    front of the column's base — short numeric labels, so sprites
    stay crisp where the race's long department names would not.
    """
    return """
  function yearLabel(text) {
    var cv = document.createElement('canvas');
    cv.width = 256; cv.height = 96;
    var ctx = cv.getContext('2d');
    ctx.font = '700 54px "Source Sans Pro", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#31333F';
    ctx.fillText(text, 128, 64);
    var tex = new THREE.CanvasTexture(cv);
    var spr = new THREE.Mesh(
      new THREE.PlaneGeometry(2.0, 0.75),
      new THREE.MeshBasicMaterial({map: tex, transparent: true}));
    return spr;
  }
"""


def trend_document(trend: pd.DataFrame,
                   height_px: int = TREND_HEIGHT_PX) -> str:
    """One self-contained HTML document drawing the 3D trend.

    Five chunky columns, one per year, standing left-to-right
    2021→2025, height = that year's share who left. On load they
    rise staggered; then a highlight cycles year to year — the
    active column turns orange, the rest stay app blue — looping
    with no buttons, while the readout above names the active
    year, its percent and its leaver count. Reduced motion: all
    columns up at once, and the highlight still steps year to
    year by instant swaps on a slower beat (and every year's
    figures sit in the legend strip regardless). Draw
    calls: 5 columns + 5 year labels + the ground = 11.
    """
    rows = trend_payload(trend)
    height_px = int(height_px)
    scene_px = height_px - _TREND_READOUT_PX - _TREND_LEGEND_PX
    final = rows[-1]
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; }}
  body {{ font-family: "Source Sans Pro", sans-serif; color: #31333F; }}
  #readout {{ height: {_TREND_READOUT_PX}px; padding: 2px 2px 0 2px;
             font-size: 26px; font-weight: 700;
             color: {CHART_ACCENT}; line-height: 1.2;
             display: flex; align-items: center; }}
  #scene {{ position: relative; width: 100%; height: {scene_px}px; }}
  #scene canvas {{ display: block; }}
  #fallback {{ position: absolute; inset: 0; display: flex;
              align-items: center; justify-content: center;
              text-align: center; padding: 0 24px;
              font-size: 0.95rem; }}
  #legend {{ padding: 6px 2px 0 2px; font-size: 0.82rem;
            line-height: 1.9; }}
  #legend .item {{ white-space: nowrap; margin-right: 14px; }}
</style>
<script type="importmap">
{{"imports": {{"three": "{THREE_CDN}"}}}}
</script>
</head>
<body>
<div id="readout">{_html.escape(_trend_readout_text(final))}</div>
<div id="scene">
  <div id="fallback">{TREND_FALLBACK_LINE}</div>
</div>
{_trend_legend_html(rows)}
<script type="module">
import * as THREE from 'three';

var DATA = {_payload_json(rows)};
var BOX = document.getElementById('scene');
var FALLBACK = document.getElementById('fallback');
var READOUT = document.getElementById('readout');
var REDUCED = !!(window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches);
var BLUE = new THREE.Color('{CHART_ACCENT}');
var ORANGE = new THREE.Color('{CHART_HIGHLIGHT}');

try {{ init(); }} catch (e) {{ /* the fallback line stays visible */ }}

function init() {{
  // The opening readout goes in FIRST (readoutText is hoisted):
  // in full mode the chart opens on the first year, and no later
  // failure may leave the server-rendered final year's line
  // standing as if the stepper had run and stopped.
  if (!REDUCED) READOUT.textContent = readoutText(0);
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

  var n = DATA.length;
  var SPACING = 3.4;
  var TOTAL_W = n * SPACING;
  var MAXH = {_TREND_MAX_HEIGHT};
  var maxPct = Math.max.apply(null, DATA.map(function (r) {{
    var p = Number(r.pct);
    return isFinite(p) ? p : 0;
  }}));

  var ground = new THREE.Mesh(
    new THREE.PlaneGeometry(TOTAL_W + 5, 8.5),
    new THREE.MeshLambertMaterial({{color: 0xEAF0F8}}));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.02;
  scene.add(ground);

  function heightFor(pct) {{
    var p = Number(pct);
    if (!isFinite(p) || !(maxPct > 0)) return 0.18;
    var h = MAXH * p / maxPct;
    return isFinite(h) ? Math.max(0.18, h) : 0.18;
  }}
  function slotX(i) {{ return (i - (n - 1) / 2) * SPACING; }}
{_year_sprite_js()}
  // One shared unit box, base at y=0; one material per column.
  var geo = new THREE.BoxGeometry(2.0, 1, 2.0);
  geo.translate(0, 0.5, 0);
  var cols = [];
  DATA.forEach(function (row, i) {{
    var mat = new THREE.MeshLambertMaterial({{color: BLUE.clone()}});
    var mesh = new THREE.Mesh(geo, mat);
    mesh.position.x = slotX(i);
    scene.add(mesh);
    var label = yearLabel(String(row.year));
    label.position.set(slotX(i), 0.42, 1.85);
    scene.add(label);
    cols.push({{mesh: mesh, mat: mat, h: 0.001,
                target: heightFor(row.pct)}});
  }});

  var camera = new THREE.PerspectiveCamera(38, 1, 0.1, 400);
  function fitCamera() {{
    var w = BOX.clientWidth, h = BOX.clientHeight;
    if (!w || !h) return false;
    camera.aspect = w / h;
    var halfTan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    var need = (TOTAL_W / 2 + 1.0) / (halfTan * camera.aspect);
    var dist = Math.max(need, 12);
    camera.position.set(dist * 0.20, dist * 0.44, dist * 0.88);
    camera.lookAt(0, 2.0, 0);
    camera.updateProjectionMatrix();
    return true;
  }}

  function readoutText(i) {{
    var r = DATA[i];
    return r.year + ' — ' + r.pct.toFixed(1) + '% left · ' +
      r.count + ' people';
  }}

  function applyHeights() {{
    cols.forEach(function (c) {{
      c.mesh.scale.y = Math.max(c.h, 0.001);
    }});
  }}

  // Size + on-screen gating, same rule as the race (see the
  // module docstring): nothing draws, and the fallback stays,
  // until the container has a real size and the camera has
  // been fitted to it; the size is re-measured on every tick
  // and on ResizeObserver signals.
  var lastW = 0, lastH = 0;
  function ensureSize() {{
    var w = BOX.clientWidth, h = BOX.clientHeight;
    if (!w || !h) return false;
    if (w !== lastW || h !== lastH) {{
      renderer.setSize(w, h);
      fitCamera();
      lastW = w; lastH = h;
    }}
    return true;
  }}
  if ('ResizeObserver' in window) {{
    new ResizeObserver(function () {{ ensureSize(); }}).observe(BOX);
  }}
  window.addEventListener('resize', ensureSize);

  function onScreen() {{
    var r = BOX.getBoundingClientRect();
    return r.width > 0 && r.bottom > 0 &&
      r.top < (window.innerHeight || 0);
  }}

  if (REDUCED) {{
    // Calm mode: all columns up at once, the final year
    // highlighted — and the highlight still steps year to year
    // by instant swaps on a slower beat (see tick). Parking it
    // on the final year forever made the chart read as stuck.
    cols.forEach(function (c, i) {{
      c.h = c.target;
      c.mat.color.copy(i === n - 1 ? ORANGE : BLUE);
    }});
    applyHeights();
  }}

  var active = REDUCED ? n - 1 : 0;
  var elapsed = 0;
  var INTRO_END = 0.13 * (n - 1) + 0.95;  // last column's rise done
  var nextSwitch = REDUCED ? 2.4 : INTRO_END + 1.2;

  var clock = new THREE.Clock();
  var firstFrame = true;
  function tick() {{
    requestAnimationFrame(tick);
    var dt = Math.min(clock.getDelta(), 0.05);  // clamp tab-switch spikes
    if (!ensureSize() || !onScreen()) return;
    elapsed += dt;
    if (REDUCED) {{
      if (elapsed >= nextSwitch) {{
        active = (active + 1) % n;
        READOUT.textContent = readoutText(active);
        nextSwitch = elapsed + 2.4;
      }}
      cols.forEach(function (c, i) {{
        c.mat.color.copy(i === active ? ORANGE : BLUE);
      }});
    }} else {{
      cols.forEach(function (c, i) {{
        var p = Math.min(Math.max((elapsed - i * 0.13) / 0.95, 0), 1);
        var e = 1 - Math.pow(1 - p, 3);  // ease-out rise
        c.h = Math.max(0.001, c.target * e);
      }});
      applyHeights();
      if (elapsed >= nextSwitch) {{
        active = (active + 1) % n;
        READOUT.textContent = readoutText(active);
        nextSwitch = elapsed + 1.75;
      }}
      var lerpRate = 1 - Math.exp(-dt * 5);
      cols.forEach(function (c, i) {{
        c.mat.color.lerp(i === active ? ORANGE : BLUE, lerpRate);
      }});
    }}
    renderer.render(scene, camera);
    if (firstFrame) {{
      firstFrame = false;
      FALLBACK.style.display = 'none';  // the scene is really up
    }}
  }}
  tick();
}}
</script>
</body>
</html>"""


def trend_html(trend: pd.DataFrame) -> None:
    """Render the 3D trend columns through a self-sizing frame."""
    components.html(trend_document(trend), height=TREND_HEIGHT_PX)
