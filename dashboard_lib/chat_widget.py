"""The floating chat widget — one chatbot, on every page.

Replaces the old Ask the Data tab (and the per-page mini-ask
boxes): exactly one chat, rendered from ``dashboard.py``
OUTSIDE the tab bar so it is present on every page for every
role.

Design (AI UI Generation skill — design-system grounding, real
content, state coverage; Web Accessibility skill — real
buttons, aria labels, visible focus, 4.5:1 contrast, answers
as text):

* A small pill button labelled "Have a question? Ask"
  sits fixed at the bottom right of the screen
  (right:22px, bottom:22px, ~42px tall, chat-bubble
  glyph — matching the Pay Equity app, Melissa Dec 11,
  2026 midday round item 4). Clicking it (or pressing it
  again — it reads "✕ Close" while open — the panel's X,
  or Escape) opens / closes the drawer above it: the
  drawer's bottom edge sits at bottom:80px, at most
  440px wide and 72vh tall. The panel is a fixed-height
  flex column: the header (the title and the X — no company
  line) and the composer never move, and the
  message list scrolls INSIDE the panel, so the X stays
  reachable however long the answers get.
* Placement does not depend on the widget's own script: the
  app injects CSS that fixes the widget's keyed container
  (``st-key-ask_widget``) to the viewport's bottom right with
  a high z-index, so the button is on screen from first paint,
  without scrolling. The widget script only resizes its own
  frame element (collapsed 226x80, open 480x640) where the
  frame allows it.
* The widget is a self-contained ``components.html`` document.
  Answers are computed IN the widget from a per-tenant,
  per-role fact pack (:func:`dashboard_lib.ask.build_fact_pack`),
  so answers are instant — no Streamlit rerun — and the
  conversation survives tab switches as long as Streamlit
  keeps the component's iframe (the document is byte-identical
  across reruns for the same tenant and role, which is what
  keeps the iframe — and its conversation — alive; a tenant or
  role switch swaps the pack and starts a fresh conversation).
* Answers lead with the conclusion in one plain sentence,
  then the one or two figures that back it — never a data
  dump (Melissa's 5,000-foot rule).
* Role scoping is structural: a pack without person rows
  cannot name an individual — there is nothing in the
  document to leak.
* Palette is the app's: blue #1F6FD6, orange #E8833A, ink on
  white. No gradients, no glass effects.
"""

from __future__ import annotations

import html as _html
import json

import streamlit as st
import streamlit.components.v1 as components

from dashboard_lib.artifacts import load_frames, load_models
from dashboard_lib.ask import (
    _columns_text, _has_how, _howto_answers,
    _split_text, _years_text, build_fact_pack,
)

# Injected into the app document by render_chat_widget: anchor
# the widget's keyed container to the viewport's bottom right.
# This is what puts the Ask button on screen from first paint —
# the previous build positioned the frame from inside the
# widget's own script, which only took effect once the frame
# had been scrolled into view, so the button seemed to live at
# the bottom of the page.
_PLACEMENT_CSS = """
<style>
.st-key-ask_widget {
  position: fixed !important;
  right: 22px !important;
  bottom: 22px !important;
  z-index: 999999 !important;
  width: auto !important;
  height: auto !important;
  margin: 0 !important;
  padding: 0 !important;
}
.st-key-ask_widget iframe {
  display: block !important;
  border: none !important;
  background: transparent !important;
}
</style>
"""

_WIDGET_CSS = """
:root{
  --blue:#1F6FD6; --orange:#E8833A; --ink:#31333F; --muted:#31333F;
  --line:#C9D4E4; --paper:#FFFFFF; --soft:#EFF4FB;
}
*{box-sizing:border-box;}
html,body{margin:0;padding:0;background:transparent;height:100%;
  overflow:hidden;
  font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
#ask-btn{position:absolute;right:8px;bottom:8px;height:42px;
  width:fit-content;
  padding:0 18px;border-radius:999px;border:2px solid #10243E;
  background:var(--blue);
  color:#FFFFFF;font-size:17px;line-height:1.3;font-weight:700;
  cursor:pointer;
  box-shadow:0 6px 18px rgba(16,36,62,.42);display:flex;
  align-items:center;justify-content:center;gap:9px;white-space:nowrap;}
#ask-btn svg{width:1.15em;height:1.15em;flex:0 0 auto;fill:#FFFFFF;}
#ask-btn.open svg{display:none;}
#ask-btn:hover{background:#185AAE;}
#ask-btn:focus-visible{outline:3px solid var(--orange);outline-offset:2px;}
#panel{position:absolute;right:0;bottom:58px;width:100%;
  height:calc(100% - 58px);
  max-width:440px;max-height:72vh;background:var(--paper);
  border:1px solid var(--line);border-radius:14px;
  box-shadow:0 10px 34px rgba(16,36,62,.30);display:none;
  flex-direction:column;overflow:hidden;
  opacity:0;transform:translateY(8px) scale(.97);
  transform-origin:bottom right;
  transition:opacity .22s cubic-bezier(0.23, 1, 0.32, 1),
             transform .22s cubic-bezier(0.23, 1, 0.32, 1),
             visibility 0s linear .22s;visibility:hidden;}
#panel.open{display:flex;opacity:1;transform:none;visibility:visible;
  transition:opacity .22s cubic-bezier(0.23, 1, 0.32, 1),
             transform .22s cubic-bezier(0.23, 1, 0.32, 1),
             visibility 0s;}
#panel.closing{display:flex;}
@media (prefers-reduced-motion: reduce){
  #panel{transform:none;transition:opacity .2s ease,
    visibility 0s linear .2s;}
  #panel.open{transform:none;transition:opacity .2s ease,visibility 0s;}
}
#panel header{flex:0 0 auto;background:var(--blue);color:#FFFFFF;
  padding:10px 14px;
  display:flex;align-items:center;justify-content:space-between;}
#panel header .title{font-size:16px;font-weight:700;}
#panel header .sub{font-size:12px;opacity:.92;}
#scope{flex:0 0 auto;padding:9px 14px 0 14px;font-size:13px;
  line-height:1.45;color:var(--ink);}
#close-btn{background:#FFFFFF;color:var(--ink);border:none;
  border-radius:8px;width:32px;height:32px;font-size:18px;font-weight:700;
  cursor:pointer;line-height:1;}
#close-btn:focus-visible{outline:3px solid var(--orange);outline-offset:2px;}
#msgs{flex:1 1 auto;min-height:0;overflow-y:auto;
  padding:12px 14px;font-size:14px;
  line-height:1.45;color:var(--ink);}
.msg{margin:0 0 12px 0;}
.msg.user{text-align:right;}
.msg.user .bubble{display:inline-block;background:var(--soft);
  border:1px solid var(--line);border-radius:12px;padding:8px 11px;
  text-align:left;max-width:88%;}
.msg.bot .bubble{display:inline-block;max-width:96%;}
.msg p{margin:0 0 7px 0;}
.msg p:last-child{margin-bottom:0;}
#typing{display:none;flex:0 0 auto;padding:0 14px 8px 14px;
  color:var(--muted);font-size:13px;}
#typing .dot{display:inline-block;width:7px;height:7px;border-radius:50%;
  background:var(--blue);margin-right:3px;animation:blink 1s infinite;}
#typing .dot:nth-child(2){animation-delay:.2s;}
#typing .dot:nth-child(3){animation-delay:.4s;}
@keyframes blink{0%,100%{opacity:.25;}50%{opacity:1;}}
@media (prefers-reduced-motion: reduce){
  #typing .dot{animation:none;opacity:.7;}
}
#chips{flex:0 0 auto;max-height:104px;overflow-y:auto;
  padding:0 12px 8px 12px;display:flex;flex-wrap:wrap;gap:6px;}
.chip{background:#FFFFFF;border:1.5px solid var(--blue);color:var(--blue);
  border-radius:999px;padding:5px 10px;font-size:12.5px;cursor:pointer;
  text-align:left;}
.chip:hover{background:var(--soft);}
.chip:focus-visible{outline:3px solid var(--orange);outline-offset:1px;}
#composer{flex:0 0 auto;display:flex;gap:8px;padding:10px 12px;
  border-top:1px solid var(--line);background:var(--paper);}
#q{flex:1;border:1.5px solid var(--line);border-radius:9px;
  padding:9px 10px;font-size:14px;color:var(--ink);}
#q:focus{outline:2px solid var(--blue);outline-offset:0;}
#send{background:var(--orange);color:#FFFFFF;border:none;border-radius:9px;
  padding:9px 16px;font-size:14px;font-weight:700;cursor:pointer;}
#send:focus-visible{outline:3px solid var(--blue);outline-offset:2px;}
"""

_WIDGET_JS = """
const PACK = __PACK_JSON__;
const $ = (id) => document.getElementById(id);
const msgs = $("msgs"), chipsBox = $("chips"), input = $("q");

// --- iframe placement. The app document anchors the widget's
// container to the viewport's bottom right (injected CSS on the
// keyed container), so the button is on screen from first paint.
// This script additionally sizes the frame itself — collapsed it
// wraps the round button (lifted above the Manage app pill),
// open it wraps the panel — and re-applies that sizing if the
// host rewrites the frame's style on a rerun.
const frame = window.frameElement;
let isOpen = false;
let wantHeight = "58px";
function placeFrame(){
  if(!frame) return;
  try{
    // The pill sits at right:22px bottom:22px, ~42px tall
    // (8px of frame around it for its shadow, so the frame
    // itself sits at 14px). Open, the frame grows up and
    // left from the same corner: the drawer is at most
    // 440px wide and 72vh tall, its bottom edge at
    // bottom:80px — 58px above the pill's frame edge —
    // with the pill still showing under it as "✕ Close".
    let drawerW = 440, drawerH = 640;
    try{
      const vw = window.parent.innerWidth || 0;
      const vh = window.parent.innerHeight || 0;
      if(vw) drawerW = Math.min(440, Math.floor(vw * 0.94));
      if(vh) drawerH = Math.min(640, Math.floor(vh * 0.72));
    }catch(e){}
    wantHeight = (isOpen ? drawerH + 58 : 58) + "px";
    frame.style.position = "fixed";
    frame.style.right = isOpen ? "22px" : "14px";
    frame.style.bottom = isOpen ? "22px" : "14px";
    frame.style.zIndex = "1000000";
    frame.style.border = "none";
    frame.style.background = "transparent";
    frame.style.width = (isOpen ? drawerW : 288) + "px";
    frame.style.height = wantHeight;
  }catch(e){}
}
function setOpen(open){
  isOpen = open;
  var panel = $("panel");
  if(open){
    panel.classList.remove("closing");
    panel.classList.add("open");
  } else if(panel.classList.contains("open")){
    // Exit the way it entered (Animate skill): fade/settle
    // back over the same 220 ms, then display:none.
    panel.classList.remove("open");
    panel.classList.add("closing");
    setTimeout(() => panel.classList.remove("closing"), 230);
  }
  $("ask-btn").classList.toggle("open", open);
  $("ask-label").textContent = open ? "✕ Close" : "Have a question? Ask";
  $("ask-btn").setAttribute("aria-expanded", open ? "true" : "false");
  placeFrame();
  if(open){ input.focus(); }
}
$("ask-btn").addEventListener("click", () => setOpen(!isOpen));
$("close-btn").addEventListener("click", () => setOpen(false));
document.addEventListener("keydown", (e) => {
  if(e.key === "Escape" && isOpen) setOpen(false);
});
placeFrame();
[400, 1200, 2500].forEach((ms) => setTimeout(placeFrame, ms));
if(frame && window.MutationObserver){
  new MutationObserver(() => {
    if(frame.style.height !== wantHeight) placeFrame();
  }).observe(frame, {attributes: true, attributeFilter: ["style"]});
}

// --- formatting helpers (same shapes as the Python answerer)
const money = (x) => "$" + Math.round(x).toLocaleString("en-US");
const pct1 = (x) => x.toFixed(1) + "%";
const num1 = (x) => (Math.round(x * 10) / 10).toString().replace(/\\.0$/, "");
const pad4 = (i) => String(i).padStart(4, "0");
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;")
                    .replace(/>/g, "&gt;");
function renderMd(text){
  const lines = esc(text).split("\\n");
  let html = "", inList = false;
  const bold = (s) => s.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
  for(const line of lines){
    if(line.startsWith("- ")){
      if(!inList){ html += "<p>"; inList = true; }
      html += bold(line) + "<br>";
    } else if(line.trim() === ""){
      if(inList){ html += "</p>"; inList = false; }
    } else {
      if(inList){ html += "</p>"; inList = false; }
      html += "<p>" + bold(line) + "</p>";
    }
  }
  if(inList) html += "</p>";
  return html;
}
function addMsg(text, who){
  const div = document.createElement("div");
  div.className = "msg " + who;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = renderMd(text);
  div.appendChild(bubble);
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}

// --- matching helpers
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9 ]/g, " ")
                      .replace(/\\s+/g, " ").trim();
function bigrams(s){ const out = {}; for(let i = 0; i < s.length - 1; i++)
  out[s.slice(i, i + 2)] = (out[s.slice(i, i + 2)] || 0) + 1; return out; }
function similarity(a, b){
  if(a === b) return 1;
  const A = bigrams(a), B = bigrams(b);
  let inter = 0, total = 0;
  for(const k in A){ total += A[k]; if(B[k]) inter += Math.min(A[k], B[k]); }
  let totalB = 0; for(const k in B) totalB += B[k];
  return total + totalB ? (2 * inter) / (total + totalB) : 0;
}
function resolveDepartment(q){
  const nq = " " + norm(q) + " ";
  let best = null;
  for(const d of PACK.departments){
    if(nq.includes(" " + norm(d.name) + " ") ||
       norm(q).includes(norm(d.name))) return d;
  }
  for(const d of PACK.departments){
    for(const tok of norm(d.name).split(" ")){
      if(tok.length < 4) continue;
      for(const qt of norm(q).split(" ")){
        const s = similarity(qt, tok);
        if(s >= 0.8 && (!best || s > best.s)) best = {d: d, s: s};
      }
    }
  }
  return best ? best.d : null;
}
function resolvePerson(nameText){
  if(!PACK.people_index) return null;
  const target = norm(nameText);
  if(!target) return null;
  // Exact full-name match.
  for(const p of PACK.people_index)
    if(norm(p.name) === target) return p;
  const tToks = target.split(" ");
  if(tToks.length >= 2){
    // A full name was given — the same rule as the Python
    // answerer (ask.resolve_employee): it resolves only to the
    // person whose EVERY name token matches, allowing a small
    // misspelling of each token. It never falls back to a
    // different person who shares one token, so "Margaret
    // Watts" cannot land on a Margaret with another surname
    // (the Dec 9 live check caught exactly that).
    for(const p of PACK.people_index){
      const pToks = norm(p.name).split(" ");
      if(pToks.length && pToks.every(pt =>
          tToks.some(t => similarity(pt, t) >= 0.85))) return p;
    }
    // Can't find: the closest whole names, offered as
    // suggestions only — never answered about.
    let scored = PACK.people_index.map(p =>
      ({p: p, s: similarity(norm(p.name), target)}));
    scored.sort((a, b) => b.s - a.s);
    return {suggestions: scored.slice(0, 3)
      .filter(x => x.s >= 0.45).map(x => x.p.name)};
  }
  // A single name: substring, then best-token fuzzy, as before.
  for(const p of PACK.people_index)
    if(norm(p.name).includes(target) || target.includes(norm(p.name)))
      return p;
  let scored = [];
  for(const p of PACK.people_index){
    let s = 0;
    for(const t of target.split(" "))
      for(const pt of norm(p.name).split(" "))
        s = Math.max(s, similarity(t, pt));
    scored.push({p: p, s: s});
  }
  scored.sort((a, b) => b.s - a.s);
  if(scored.length && scored[0].s >= 0.85) return scored[0].p;
  return {suggestions: scored.slice(0, 3).filter(x => x.s >= 0.5)
                             .map(x => x.p.name)};
}

// The reasons framing (item 19): the statistics point to
// why, from what the people who left had in common. A sentence
// about a reasons column appears only when the loaded file
// actually carries one, naming it; otherwise no such
// sentence at all.
function reasonsColumnLine(){
  if(!PACK.reasons_column) return "";
  return " This file also carries a '" + PACK.reasons_column +
    "' column, so the reason each person gave is in the " +
    "file alongside the patterns.";
}
const STATISTICS_LINE = PACK.statistics_line ||
  ("The statistics point to why. Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion. " +
  "Patterns " +
  "across the file — everyone who left compared " +
  "with everyone who stayed, and what the leavers " +
  "had in common in the columns the file carries.");
const VOL = PACK.has_how ? " voluntarily" : "";
const ASSUMPTION = PACK.forecast_assumption ||
  ("if people keep leaving at the same rate as in " +
   "the file and nothing changes; if fewer people " +
   "leave, the money is less. It is an assumption " +
   "about next year, not a promise.");
const HOWTO_FALLBACK = {
  pages: "There are eight pages, in order.\\n\\n" +
    "**Overview** — what people leaving costs and " +
    "what is coming in the next 12 months.\\n\\n" +
    "**People who left and why people might " +
    "leave** — who already left, and what they " +
    "had in common.\\n\\n**Risk Explorer** — who " +
    "might leave next, one person at a time.\\n\\n" +
    "**Survival Curves** — when each group tends " +
    "to leave.\\n\\n**Fairness Audit** — checks the " +
    "prediction does not treat any group " +
    "unfairly.\\n\\n**Pay & Equity** — salary " +
    "compared with typical pay.\\n\\n**What we can " +
    "do to save it** — changes ranked by dollars " +
    "protected over the next 12 months.\\n\\n" +
    "**Export** — lists and summaries as " +
    "spreadsheets.",
  uploading: "Drop a people file into the upload " +
    "box on the Overview, and every page works " +
    "from that file. The x on the upload box " +
    "clears it. Save this year's file, right " +
    "under the upload box, saves it for everyone " +
    "invited.\\n\\nThe people file has one row " +
    "per person. The columns the app reads are " +
    "Name, Department, Monthly pay (salary a " +
    "year, the column times 12), Years at " +
    "company, and Left, plus — when the file has " +
    "them — Bonus (dollars a year; salary plus " +
    "bonus compared with typical pay), Job role, " +
    "Job level, Manager, Gender, " +
    "Age, Race, Works overtime, Benefits cost, " +
    "Year left, Quarter left, and How they left.",
  export: "The Export page is where the lists " +
    "and summaries come out as spreadsheets: the " +
    "people at high risk, the department summary, " +
    "who left by group, and a one-page summary.",
  high_risk: "High Risk means a chance of " +
    "leaving above 35% within a year.\\n\\nAbove " +
    "15% up to 35% is Moderate Risk, and 15% or " +
    "below is Low Risk.",
  typical_pay: "Typical pay is the middle " +
    "salary a year among the people in that " +
    "group in this file, worked out from the " +
    "Monthly pay column (times 12). Where the " +
    "file has a Bonus column, salary plus bonus " +
    "is compared with typical pay.",
  prediction: "The statistics point to why. Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.\\n\\n" +
    "The people file has one row per person, and " +
    "the app counts patterns across those rows: " +
    "everyone who left, everyone who stayed, and " +
    "what the leavers had in common in the " +
    "columns the file carries.\\n\\nApplying that " +
    "pattern to one person is an assumption, not " +
    "a known reason they will leave.",
  saving: "One saved people file for each year. " +
    "Save the same year again whenever the file " +
    "changes — the newer file replaces the older " +
    "one. It is saved " +
    "in the cloud, privately. Only people " +
    "invited by name can sign in, and everyone " +
    "invited sees everything. Quarters come from " +
    "the Quarter left column in the saved file."
};
function howtoAnswer(topic){
  const pack = PACK.howto || {};
  return pack[topic] || HOWTO_FALLBACK[topic] || "";
}

// --- answer families (same routing order as the Python answerer;
// every answer leads with its conclusion)
function splitSentence(vol, invol, blank, people, where){
  if(vol === null || vol === undefined)
    return "This file has no How they left column, " +
      "so leavers cannot be split into voluntary " +
      "and involuntary here.";
  let out = "Of those leavers" + (where || "") + ", " +
    vol.toLocaleString("en-US") + " left voluntarily (" +
    (people ? (vol / people * 100).toFixed(1) : "0.0") +
    "% of the group) and " +
    invol.toLocaleString("en-US") +
    " left involuntarily (" +
    (people ? (invol / people * 100).toFixed(1) : "0.0") +
    "%), from the How they left column.";
  if(blank) out += " For " + blank.toLocaleString("en-US") +
    " leavers the How they left column is blank, so " +
    "they are in the total but in neither count.";
  return out;
}
function deptAnswer(d){
  const rel = d.pct > PACK.company_pct + 0.5
    ? "losing people faster than the company as a whole"
    : (d.pct < PACK.company_pct - 0.5
       ? "losing people more slowly than the company as a whole"
       : "losing people at about the company rate");
  let out = "**" + d.name + " is " + rel + ".**\\n\\n" +
    "It has lost " + d.left + " of its " + d.people +
    " people — " + pct1(d.pct) + " against " +
    pct1(PACK.company_pct) + " across the whole " +
    "company. Those percentages count everyone " +
    "who left: the people marked as left in the " +
    "Left column, divided by everyone in the " +
    "department" +
    (PACK.period_phrase
      ? ", and the leavers included are the people " +
        "who left " + PACK.period_phrase : "") +
    ".\\n\\n" +
    splitSentence(d.voluntary, d.involuntary,
                  d.blank_how, d.people) +
    "\\n\\nAbout " + Math.round(d.expected) +
    " more are expected to leave" + VOL +
    " in the next 12 months — that adds up the " +
    "chance of leaving" + VOL + " of everyone " +
    "still there — putting about " + money(d.money) +
    " of replacement cost at risk, which weights " +
    "each person's chance by their yearly salary " +
    "at one year's salary per person who leaves, " +
    "a guess labelled as one.\\n\\n" +
    "That is what the money looks like " + ASSUMPTION;
  out += "\\n\\n" + d.driver_text;
  return out;
}
function personAnswer(p){
  const detail = (PACK.people || []).find(x => x.id === p.id);
  const status = p.left ? "has already left the company" : "is still here";
  const head = "**" + p.name + "** (#" + pad4(p.id) + ") — " +
    p.department + (detail && detail.job_role
      ? ", " + detail.job_role : "") + ". " +
    p.tier + ": a " + pct1(p.pct) + " chance of leaving" +
    VOL + " within a year, and this person " + status + "." +
    (p.tier === "High Risk"
      ? " High Risk means a chance above 35% within a year."
      : "");
  if(!detail)
    return head + "\\n\\nFor their full reasons, open them in the " +
      "Risk Explorer.";
  let out = head;
  out += "\\n\\n" + (PACK.chance_how_line ||
    ("That chance is worked out from their row in " +
     "the file, using the columns the file carries. " +
     "Applying the pattern to one person " +
     "is an assumption, not a known reason they " +
     "will leave."));
  out += "\\n\\n" + (detail.push_labels.length
    ? "What's pushing them out, from their row in the " +
      "file: " + detail.push_labels.join("; ") + "."
    : "No strong push toward leaving stands out in their " +
      "row in the file.");
  if(detail.manager_count_text &&
     detail.push_labels.some(l => /manager/i.test(l)))
    out += "\\n\\nThe manager number worked out: " +
      detail.manager_count_text + ". That is worked out from " +
      (PACK.has_how
        ? "the Manager and How they left columns in the file — "
        : "the Manager and Left columns in the file — ") +
      "it means this manager has already lost " +
      "several people, which is why it pushes this person's " +
      "chance up.";
  out += "\\n\\nWhy employees stay — published research says " +
    "people stay for: " + (PACK.stay_factors || []).join("; ") +
    ". That is research about people generally, not numbers " +
    "from this file.";
  out += "\\n\\n" + detail.fix_line;
  return out;
}
function attentionAnswer(){
  if(PACK.attention){
    const lines = PACK.attention.map(p => "- **" + p.name + "** (#" +
      pad4(p.id) + ", " + p.department + ") — " + pct1(p.pct) +
      " chance of leaving" + VOL + " within a year, " +
      p.tier + ".");
    return "**Start with the people at the top of the risk " +
      "list** — the highest chance of leaving" + VOL +
      " within a year, among people still here.\\n\\n" +
      "Each chance is worked out from their row " +
      "in the file, matched against the " +
      "patterns of everyone who left" + VOL +
      " and everyone who stayed. Applying a " +
      "pattern to one person is an assumption, not " +
      "a known reason they will leave. High Risk " +
      "means a chance above 35% within a year.\\n\\n" +
      "That is what the money looks like " + ASSUMPTION +
      "\\n\\n" + lines.join("\\n");
  }
  const lines = (PACK.attention_departments || []).map(d => "- **" +
    d.name + "** — " + money(d.money) + " of replacement money at " +
    "risk over the next 12 months, " + d.high +
    " people in the High Risk group.");
  return PACK.restriction_line + "\\n\\n**At department level, " +
    "attention belongs here first** — ranked by replacement " +
    "money at risk over the next 12 months, which weights " +
    "each person still here's chance of leaving" + VOL +
    " within a year by their yearly salary at one " +
    "year's salary per person who leaves, a guess " +
    "labelled as one.\\n\\nThe High Risk count is the " +
    "people still here whose chance of leaving" + VOL +
    " within a year is above 35%.\\n\\n" +
    "That is what the money looks like " + ASSUMPTION +
    "\\n\\n" + lines.join("\\n");
}
function changedAnswer(){
  const c = PACK.changed;
  if(c.no_year_data)
    return "This file doesn't include the year people left, " +
      "so I can't say whether the numbers rose or fell over " +
      "time — the pages show the file's totals.\\n\\n" +
      (PACK.years_text || "");
  const plain = (t) => (t || "")
    .replace("Turnover **rose**",
             "The percentage who left **rose**")
    .replace("Turnover **fell**",
             "The percentage who left **fell**")
    .replace("Turnover **held steady**",
             "The percentage who left **held steady**")
    .replace(/turnover/g, "the percentage who left");
  let out = "**Across " + c.first_year + "–" + c.last_year +
    ", the percentage who left has " + c.direction +
    "** — from " + pct1(c.first_pct) + " in " + c.first_year +
    " to " + pct1(c.last_pct) + " in " + c.last_year +
    ".\\n\\nEach year's percentage counts everyone " +
    "who left that year: the people whose Year " +
    "left column says that year, divided by " +
    "everyone employed during that year.\\n\\n" +
    plain(c.direction_line);
  if(c.rise_line) out += "\\n\\n" + plain(c.rise_line);
  if(c.fall_line) out += "\\n\\n" + plain(c.fall_line);
  return out;
}
function costAnswer(){
  const b = PACK.board;
  let totals = b.totals_text;
  if(!totals){
    totals = b.n_leavers + " people have left";
    if(b.period_clause) totals += ", " + b.period_clause;
    if(b.n_voluntary || b.n_involuntary)
      totals += " — " + b.n_voluntary + " voluntary and " +
        b.n_involuntary + " involuntary";
    totals += ".";
  }
  return "**People who left have cost about " +
    money(b.total_cost) + " in replacement costs.**\\n\\n" +
    totals + "\\n\\n" +
    "That cost counts everyone who left and is " +
    "priced at one year's salary for each person " +
    "who left, from the Monthly pay column in the " +
    "file. That one year's salary is a guess, " +
    "labelled as one.\\n\\n" +
    "Looking ahead, about " +
    Math.round(b.forecast_leavers) + " people still here are " +
    "expected to leave" + VOL + " in the next 12 months — " +
    "that adds up the chance of leaving" + VOL +
    " of everyone still here — putting about **" +
    money(b.dollars_at_risk) +
    "** of replacement cost at risk, which weights each " +
    "person's chance by their yearly salary at " +
    "that same one-year's-salary guess.\\n\\n" +
    "That is what the money looks like " + ASSUMPTION;
}
function fairnessAnswer(){
  const f = PACK.fairness;
  if(!f.total)
    return "This file doesn't include gender, age " +
      "or race columns, so the fairness checks " +
      "aren't run — there are no groups to check " +
      "the prediction against.\\n\\nGender, age and " +
      "race are never used as reasons for a " +
      "person's chance of leaving.";
  const head = "**Of the " + f.total + " fairness checks that " +
    "could run — three each for " + f.chars_text + " — " +
    f.passed + " pass and " + f.flagged.length +
    " are flagged.**" + (f.not_checked ?
    " " + f.not_checked + " checks could not run: too few " +
    "people, or only one group in the file." : "");
  const tail = "Gender, age and race are never used as " +
    "reasons for a person's chance of leaving — they are only " +
    "checked, here and on the Fairness Audit page, where " +
    "every check is shown group by group.";
  let middle;
  if(f.flagged.length){
    const listing = f.flagged.map(x => x.check + " (for " +
      x.characteristic + ")").join("; ");
    middle = "The flags are on: " + listing + ". A flag marks " +
      "where the numbers should not be trusted group by " +
      "group until someone has looked closely.";
  } else {
    middle = "No check is flagged: every check that could " +
      "run sits inside this page's flag lines. That is not " +
      "proof the predictions are fair — it means nothing " +
      "crossed the line where someone should look closer.";
  }
  return [head, middle, f.how_line || "", tail]
    .filter(x => x).join("\\n\\n");
}
function payAnswer(){
  const p = PACK.pay;
  return "**" + p.people.toLocaleString("en-US") +
    " people still here are paid a salary below typical " +
    "pay " + (PACK.typical_where || "for their job level") +
    ".**\\n\\nTypical pay is the middle salary of the " +
    (PACK.typical_group || "people at that job level") +
    " in the file, and the count compares each person " +
    "still here's salary in the Monthly pay column with " +
    "that middle figure.\\n\\nA salary below typical pay is " +
    "one of the things the people who left" + VOL +
    " had in common — salary is on the leaving side.\\n\\n" +
    STATISTICS_LINE + reasonsColumnLine() +
    "\\n\\n" + p.pointer;
}

function stayAnswer(){
  const s = PACK.stay;
  const p1 = s.total_leavers
    ? Math.round(s.first_year / s.total_leavers * 100) : 0;
  const p2 = s.total_leavers
    ? Math.round(s.first_two / s.total_leavers * 100) : 0;
  return "**The middle Years at company figure in " +
    "this file is " + s.median_years.toFixed(1) +
    " years.**\\n\\nThat is the middle (median) value " +
    "of the Years at company column for everyone " +
    "in the file — people still here and people " +
    "who left both included" +
    (s.period_phrase ? ", " + s.period_phrase : "") +
    ".\\n\\nOf the " +
    s.total_leavers.toLocaleString("en-US") +
    " people who left — everyone who left, worked out " +
    "from the Left column — " +
    s.first_two.toLocaleString("en-US") +
    " (" + p2 + "%) went within their first two years, and " +
    s.first_year.toLocaleString("en-US") + " (" + p1 + "%) in " +
    "their first year alone, worked out from the Years " +
    "at company column.\\n\\n" +
    (s.split_text ? s.split_text + "\\n\\n" : "") +
    (s.early_voluntary !== null &&
     s.early_voluntary !== undefined
      ? "Of those " +
        s.first_two.toLocaleString("en-US") +
        " early leavers, " +
        s.early_voluntary.toLocaleString("en-US") +
        " left voluntarily and " +
        s.early_involuntary.toLocaleString("en-US") +
        " left involuntarily, from the How they left " +
        "column.\\n\\n" : "") +
    "The first two years are where keeping people is won or " +
    "lost.\\n\\nWhy employees stay — published research says " +
    "people stay for: " + (PACK.stay_factors || []).join("; ") +
    ". That is research about people generally, not numbers " +
    "from this file.";
}
function reasonsAnswer(){
  const listing = PACK.reasons.map((r, i) => (i + 1) + ". " + r)
    .join(", ");
  let out = "**The biggest things the people who left" +
    VOL + " had in common are: " + listing + ".**";
  if(PACK.manager_top)
    out += "\\n\\nThe manager is the single biggest " +
      "reason — people leave managers.";
  out += "\\n\\n" + STATISTICS_LINE + reasonsColumnLine() +
    "\\n\\nThe list is worked out by comparing everyone who " +
    "left" + VOL + " with everyone who stayed and ranking " +
    "the columns this file carries — " +
    (PACK.chance_columns_text ||
     "the columns the file carries") +
    " — by how strongly each separated the " +
    "leavers from the stayers.\\n\\nThere are no " +
    "ratings and no survey scores behind these — every " +
    "reason comes from a column in the file. Applying the " +
    "pattern to one person is an assumption, not a known " +
    "reason that person will leave.";
  return out;
}
function benefitsAnswer(){
  if(PACK.benefits && PACK.benefits.in_file === false)
    return "This file has no Benefits cost column, so " +
      "better benefits cannot be tested from it. Add that " +
      "column — what each person's package is worth in " +
      "dollars a year — and the app can work it out from " +
      "the file.";
  const lines = PACK.benefits.tiers.map(t => "- " +
    money(t.cost) + " a year");
  return "**The Benefits cost column says what each person's " +
    "package is worth in dollars a year** — no rating, and " +
    "that column does not say what the cover includes. " +
    "People still here average about " +
    money(PACK.benefits.blended) +
    " per person per year, worked out from that column. " +
    "Better benefits — a richer package worth more dollars " +
    "a year — is one of the what-if changes, because a " +
    "low-value package is one of the things the people who " +
    "left" + VOL + " had in common.\\n\\nThe package values in that column:\\n" +
    lines.join("\\n");
}
function whatifAnswer(lever){
  const w = (PACK.whatif || {})[lever];
  if(!w) return null;
  const head = "If " + w.group_text + " (" +
    w.people.toLocaleString("en-US") + " people) were " +
    w.change_text + ", expect ";
  const how = lever === "early"
    ? "How that is worked out: the people still " +
      "here in their first two years are worked out " +
      "from the Years at company column, and their " +
      "chances of leaving" + VOL + " within a year " +
      "are added up and cut by the guessed 20%. " +
      "Weighting each person's cut in chance by " +
      "their yearly salary gives the dollars."
    : "How that is worked out: each of those real " +
      "people still here has just that one thing " +
      "in their row in the file changed and their " +
      "chance of leaving" + VOL + " within a year " +
      "worked out again. The drops in chance add " +
      "up to the fewer leavers, and weighting each " +
      "drop by that person's yearly salary gives " +
      "the dollars.";
  const tail = "\\n\\n" + how +
    (w.threshold_text ? "\\n\\n" + w.threshold_text : "") +
    "\\n\\nThe dollars price replacing each person " +
    "at one year's salary, which is a guess, " +
    "labelled as one, and they do not subtract " +
    "what the change itself would cost. That is " +
    "what the money looks like " + ASSUMPTION;
  if(w.avoided >= 0){
    const avoided = Math.round(w.avoided).toString();
    return "**That change would keep about " + avoided +
      " people and save about " + money(w.dollars) + ".**\\n\\n" +
      head + "about **" + avoided + " fewer people leaving" +
      VOL + "** over the next 12 months, worth about **" +
      money(w.dollars) +
      "** in replacement costs avoided." + tail;
  }
  const more = Math.round(Math.abs(w.avoided)).toString();
  return "**That change would not help — expect " +
    "about " + more + " more people leaving.**\\n\\n" +
    head + "about **" + more + " more people leaving" +
    VOL + "** over the next 12 months, adding about **" +
    money(Math.abs(w.dollars)) +
    "** in replacement costs." + tail;
}
function fallbackAnswer(){
  const top = PACK.departments[0];
  return PACK.fallback_opening + "\\n\\n" +
    PACK.suggestions.map(s => "- " + s).join("\\n") +
    "\\n\\nYou can also ask about a department — for example, " +
    "\\"Why is " + top.name + " losing people?\\"";
}
const LEVERS = [
  ["early", /first two years|early support|onboarding|new starter|new joiner/],
  ["manager", /manager|boss/], ["benefits", /benefit/],
  ["pay", /pay|salary|raise|below the middle/],
  ["overtime", /overtime/],
];
function countsAnswer(){
  const c = PACK.counts;
  let out = "**This file holds " + c.people.toLocaleString("en-US") +
    " people, and " + c.leavers.toLocaleString("en-US") +
    " have left (" + c.pct.toFixed(1) + "% of everyone " +
    "in the file — the people who left divided by " +
    "everyone in the file), costing about " +
    money(c.cost) + " in replacement costs.**";
  if(PACK.years_text) out += "\\n\\n" + PACK.years_text;
  if(PACK.split_text) out += "\\n\\n" + PACK.split_text;
  out += "\\n\\nThose counts come straight from the " +
    "file, one row per person" +
    (PACK.columns_text
      ? ", from " + PACK.columns_text : "") +
    ". The cost is priced at one year's salary " +
    "for each person who left, from the Monthly " +
    "pay column — that one year's salary is a " +
    "guess, labelled as one.\\n\\n" +
    "The department with the most leavers is " +
    c.top_dept + ", with " +
    c.top_dept_left.toLocaleString("en-US") +
    " people gone, worked out from the Department " +
    "and Left columns. " +
    splitSentence(c.top_dept_voluntary,
                  c.top_dept_involuntary,
                  c.top_dept_blank_how,
                  c.top_dept_people,
                  " in " + c.top_dept) +
    "\\n\\n" + PACK.counts_line;
  return out;
}
function answer(qRaw){
  const q = qRaw.toLowerCase();
  if(/\b(save|saved|saving|quarter|quarters|cloud|stored|storage)\b/.test(q) ||
     (q.includes("where is") && q.includes("file")) ||
     q.includes("where does"))
    return PACK.saving_answer || howtoAnswer("saving");
  if(/what pages|which pages|pages are there|how do i use|how does this app work|what can i ask/.test(q))
    return howtoAnswer("pages");
  if(/upload|drop in|add my file|add a file|what file|which columns|what columns/.test(q))
    return howtoAnswer("uploading");
  if(/\\bexport\\b|download|spreadsheet/.test(q))
    return howtoAnswer("export");
  if((q.includes("high risk") &&
      /mean|what is|what does/.test(q)) || q.trim() === "high risk")
    return howtoAnswer("high_risk");
  if(q.includes("typical pay") &&
     /mean|what is|worked out|how is/.test(q))
    return howtoAnswer("typical_pay");
  if(/how does the prediction|how can it predict|how does it predict|how is the percentage worked out|how is the chance worked out|how does the model/.test(q))
    return howtoAnswer("prediction");
  if(PACK.counts_only) return countsAnswer();
  // what-if first (mirrors the Python routing: a lever plus an
  // explicit "what if" or an action verb)
  const hasIf = q.includes("what if") ||
    /\\b(fix|improve|raise|stop|promote|move|change|give|support)\\b/.test(q);
  if(hasIf){
    for(const [lever, rx] of LEVERS)
      if(rx.test(q)){ const a = whatifAnswer(lever); if(a) return a; }
  }
  // a named person: "tell me about / who is" patterns, or a
  // full name appearing in the question (mirrors the Python
  // routing — a bare "about" never routes to a person)
  let pm = qRaw.match(/(?:tell me about)\\s+(.+)/i) ||
           qRaw.match(/(?:who is|who's)\\s+(.+)/i);
  if(!pm && PACK.people_index){
    const nq = " " + norm(qRaw) + " ";
    for(const p of PACK.people_index){
      if(nq.includes(" " + norm(p.name) + " ")){ pm = [null, p.name]; break; }
    }
  }
  if(pm){
    const nameText = pm[1].replace(/\\?$/, "")
      .replace(/\\s+(leaving|at risk)$/i, "");
    if(!PACK.people_index)
      return PACK.restriction_line + " Ask me about a department " +
        "instead — for example, \\"Why is " +
        PACK.departments[0].name + " losing people?\\"";
    const found = resolvePerson(nameText);
    if(found && found.name) return personAnswer(found);
    if(found && found.suggestions && found.suggestions.length)
      return "I couldn't find anyone called \\"" + nameText +
        "\\" here. Closest matches: " + found.suggestions.join(", ") +
        ". Check the spelling, or pick the person in the Risk Explorer.";
    return "I couldn't find anyone called \\"" + nameText +
      "\\" here. Check the spelling, or pick the person in the " +
      "Risk Explorer.";
  }
  if(/attention|most at risk|riskiest|who is most likely|who's most likely|who should/.test(q))
    return attentionAnswer();
  if(/what changed|changed|trend|getting worse|getting better|over time|direction/.test(q))
    return changedAnswer();
  const dept = resolveDepartment(qRaw);
  if(dept && /why|leav|losing|attrition|risk|how is|tell me/.test(q))
    return deptAnswer(dept);
  if(/fair|bias|discriminat|equal/.test(q)) return fairnessAnswer();
  if(/benefit/.test(q)) return benefitsAnswer();
  if(/pay|salary|salaries|wage|compensation|underpaid|pay gap|gap/.test(q))
    return payAnswer();
  if(/hir|recruit|applicant|candidate|funnel|posting|vacanc/.test(q))
    return "That is talent acquisition — this app covers " +
      "who left, who might leave next, and what that costs.";
  if(/how long|stay|first year|early|new joiner|new starter|tenure|when do people leave/.test(q))
    return stayAnswer();
  if(/why do people leave|main reason|top reason|biggest reason|drivers|causes|have in common|people who left/.test(q))
    return reasonsAnswer();
  if(/cost|money|expensive|\\$|spend/.test(q)) return costAnswer();
  if(dept) return deptAnswer(dept);
  return fallbackAnswer();
}

// --- conversation wiring
function ask(text){
  const q = (text || "").trim();
  if(!q) return;
  addMsg(q, "user");
  input.value = "";
  const typing = $("typing");
  typing.style.display = "block";
  msgs.scrollTop = msgs.scrollHeight;
  setTimeout(() => {
    typing.style.display = "none";
    addMsg(answer(q), "bot");
  }, 450);
}
$("send").addEventListener("click", () => ask(input.value));
input.addEventListener("keydown", (e) => {
  if(e.key === "Enter"){ e.preventDefault(); ask(input.value); }
});
for(const s of PACK.suggestions){
  const b = document.createElement("button");
  b.className = "chip"; b.type = "button"; b.textContent = s;
  b.addEventListener("click", () => ask(s));
  chipsBox.appendChild(b);
}
"""


def build_chat_document(pack: dict) -> str:
    """The widget's full HTML document for one tenant + role.

    Deterministic in the pack (sorted JSON), which is what
    keeps the component's iframe — and the conversation inside
    it — alive across Streamlit reruns.
    """
    pack_json = json.dumps(pack, sort_keys=True).replace("</", "<\\/")
    script = _WIDGET_JS.replace("__PACK_JSON__", pack_json)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, "
        "initial-scale=1\">\n"
        f"<style>{_WIDGET_CSS}</style>\n</head>\n<body>\n"
        "<button id=\"ask-btn\" type=\"button\" "
        "aria-label=\"Have a question? Ask\" "
        "aria-expanded=\"false\" aria-controls=\"panel\">"
        "<svg viewBox=\"0 0 24 24\" aria-hidden=\"true\">"
        "<path d=\"M4 3h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-5 "
        "4v-4H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z\"/></svg>"
        "<span id=\"ask-label\">Have a question? Ask</span>"
        "</button>\n"
        "<section id=\"panel\" role=\"dialog\" "
        "aria-label=\"Have a question? Ask\">\n"
        "<header><div><div class=\"title\">"
        "Have a question? Ask</div></div>"
        "<button id=\"close-btn\" type=\"button\" "
        "aria-label=\"Close chat\">&times;</button></header>\n"
        "<div id=\"scope\">Ask anything about this app — "
        "the pages, the numbers, the file, saving and "
        "quarters.</div>\n"
        "<div id=\"msgs\" aria-live=\"polite\"></div>\n"
        "<div id=\"typing\" aria-hidden=\"true\">"
        "<span class=\"dot\"></span><span class=\"dot\"></span>"
        "<span class=\"dot\"></span> thinking</div>\n"
        "<div id=\"chips\" aria-label=\"Suggested questions\"></div>\n"
        "<div id=\"composer\">"
        "<input id=\"q\" type=\"text\" aria-label=\"Type your question\" "
        "placeholder=\"Type your question…\">"
        "<button id=\"send\" type=\"button\">Ask</button></div>\n"
        "</section>\n"
        f"<script>{script}</script>\n"
        "</body>\n</html>\n"
    )


@st.cache_resource
def _fact_pack_cached(tenant_id: str, role: str) -> dict:
    """The fact pack, built at most once per (tenant, role)
    for the whole server process.

    The build is heavy model work (the what-if levers and the
    per-person reasons). When it was kept only in session
    state, a run that got replaced before it could store the
    pack left the NEXT run to build it again from scratch —
    and a script run does not finish while it is building, so
    the browser went on showing the previous page's leftover
    elements until the build finally landed (the upload →
    clear-the-upload run was the visible case: the clean Overview
    rendered at once, but the file's numbers stayed on screen
    for minutes, and a run stuck behind the explainer cache
    lock held by the replaced run's still-computing thread
    made it look permanent). A process-wide cache ends the
    convoy: the build happens at most once — a replaced run's
    thread still lands its result in the cache — and every
    later run, in any session, is served instantly.
    """
    frames = load_frames(tenant_id)
    models = load_models(tenant_id)
    return build_fact_pack(frames, models, role)


def _enrich_counts_pack(pack: dict, frames: dict) -> dict:
    """Add the wording fields the widget needs to a
    counts-only pack (built in upload_model, which
    carries only the counts): period, split, columns,
    how-to answers, saving, and plain starter
    questions — so counts-only mode still answers
    how-to and saving questions."""
    df = frames["df"]
    pack = dict(pack)
    pack["has_how"] = _has_how(df)
    pack["years_text"] = _years_text(df)
    pack["split_text"] = _split_text(df)
    pack["columns_text"] = _columns_text(df)
    pack["howto"] = _howto_answers(frames)
    pack["saving_answer"] = pack["howto"]["saving"]
    gate = ("under 10 voluntary leavers, because "
            "this file says how people left and the "
            "prediction is learned from the voluntary "
            "leavers"
            if _has_how(df) else "under 10 leavers")
    pack["counts_line"] = (
        "This file is too small to work chances of "
        "leaving out from — under 50 people, or "
        + gate + " — so the pages show the counts "
        "from the file only.\
\
"
        "No chances of leaving are shown, because "
        "there are not enough people in the file to "
        "work them out honestly.")
    pack["suggestions"] = [
        "What pages are there?",
        "How do I upload a people file?",
        "How does saving work?",
        "What does High Risk mean?",
    ]
    pack["fallback_opening"] = (
        "I can answer anything about this app — the "
        "pages, uploading, saving and quarters, and "
        "the counts in this file. Try one of these:")
    return pack


def render_chat_widget(frames: dict, models: dict, role: str) -> None:
    """Render the floating chat for the current tenant + role.

    Called once from ``dashboard.py``, outside the page
    navigation. The fact pack comes from a process-wide cache
    (see :func:`_fact_pack_cached`), mirrored into session
    state; switching tenant or role rebuilds it and the
    widget document changes, so the conversation starts fresh.

    The placement CSS is injected here, with the widget, so the
    keyed container is anchored to the viewport's bottom right
    from first paint — the button never waits for a scroll. The
    component starts at the collapsed button's size; the
    widget's own script grows its frame when the panel opens.
    """
    key = f"chat_pack:{frames['tenant']['id']}:{role}"
    pack = st.session_state.get(key)
    if pack is None:
        if frames.get("counts_only"):
            # A counts-only upload has no model: the pack is
            # the file's counts, and the widget answers from
            # them (the JS countsAnswer).
            from . import upload_model
            pack = _enrich_counts_pack(
                upload_model.counts_fact_pack(frames, role),
                frames)
        elif frames.get("upload_mode"):
            # The active dataset is the uploaded file: build
            # the pack from these frames directly — the cached
            # path loads a TENANT's artifacts, which is the
            # general dataset, not this file.
            pack = build_fact_pack(frames, models, role)
        else:
            pack = _fact_pack_cached(frames["tenant"]["id"], role)
        st.session_state[key] = pack
    st.markdown(_PLACEMENT_CSS, unsafe_allow_html=True)
    with st.container(key="ask_widget"):
        components.html(
            build_chat_document(pack), height=58, scrolling=False)
