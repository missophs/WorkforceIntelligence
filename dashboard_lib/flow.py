"""Page flow: the Continue / Back controls at each tab's foot.

Built for Melissa's flow complaint ("the way it flows does
not work"): every tab ends with a clear way onward — a
"Continue to <next tab> →" control, plus "← Back to
<previous tab>" where there is one — modelled on the sister
app's Next-button flow.

How it works: Streamlit tabs are buttons in the PARENT
document (``button[role="tab"]`` inside
``div[data-baseweb="tab-list"]``); a ``components.html``
script can reach the parent document because Streamlit serves
components same-origin, find the tab whose text matches the
target label, click it, and scroll the tab bar into view
(``scrollIntoView`` on the tab list — NOT the top of the
page). If the parent document cannot be reached (a different
embedding, a future Streamlit change), the script catches the
failure and the control degrades to a labelled hint telling
the reader to use the tab bar — it still renders, labelled,
rather than failing silently.

Chat is NOT here any more: the per-page mini-ask boxes were
replaced (Melissa's direction change) by the single floating
chat widget — see :mod:`dashboard_lib.chat_widget`. This
module is flow only.

What is proven where: the click mechanism is exercised
against a DOM replica of the tab bar and against the real
local Streamlit app in the Chromium rig (see the fix-pass
report); the live Cloud parent-DOM structure can only be
confirmed on the deployed app.
"""

from __future__ import annotations

import html as _html
import json

import streamlit as st
import streamlit.components.v1 as components

from dashboard_lib.tenancy import TAB_LABELS

_FLOW_HEIGHT = 56


def _flow_script(target_label: str | None,
                 hint: str) -> str:
    """The component document for one flow control."""
    target_js = json.dumps(target_label)
    hint_js = json.dumps(hint)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><style>
  body {{ margin: 0; font-family: -apple-system, "Segoe UI", Roboto,
         Helvetica, Arial, sans-serif; }}
  .flow-btn {{ display: inline-block; background: #1F6FD6; color: #FFFFFF;
    border: none; border-radius: 9px; padding: 10px 18px;
    font-size: 15px; font-weight: 600; cursor: pointer; }}
  .flow-btn:hover {{ background: #185AAE; }}
  .flow-btn:focus-visible {{ outline: 3px solid #E8833A;
    outline-offset: 2px; }}
  .flow-hint {{ display: none; color: #44546A; font-size: 14px;
    padding: 10px 2px; }}
</style></head><body>
<button class="flow-btn" id="go" type="button"
  aria-label="{_html.escape(hint, quote=True)}">{
    _html.escape(hint)}</button>
<div class="flow-hint" id="hint" role="note"></div>
<script>
(function () {{
  var target = {target_js};
  var hintText = {hint_js};
  var btn = document.getElementById("go");
  function degrade() {{
    btn.style.display = "none";
    var hint = document.getElementById("hint");
    hint.textContent = hintText +
      " — use the tabs at the top of the page.";
    hint.style.display = "block";
  }}
  btn.addEventListener("click", function () {{
    try {{
      var doc = window.parent.document;
      var tabs = doc.querySelectorAll('button[role="tab"]');
      var wanted = null;
      for (var i = 0; i < tabs.length; i++) {{
        if (tabs[i].textContent.trim() === target) {{ wanted = tabs[i]; break; }}
      }}
      if (!wanted) {{ degrade(); return; }}
      wanted.click();
      var bar = doc.querySelector('div[data-baseweb="tab-list"]');
      var anchor = bar || wanted;
      setTimeout(function () {{
        anchor.scrollIntoView({{ block: "start", behavior: "smooth" }});
      }}, 60);
    }} catch (err) {{
      degrade();
    }}
  }});
}})();
</script></body></html>"""


def render_tab_footer(frames: dict, models: dict, role: str,
                      tab_keys: list[str], key: str) -> None:
    """The Continue / Back controls for tab ``key``.

    (``frames``/``models``/``role`` are accepted for call-site
    symmetry with the other tab renderers; the flow controls
    themselves need only the tab order.) The last tab gets
    Back only; the first gets Continue only; middle tabs get
    both, side by side (two small components, so each keeps
    its own click script).
    """
    index = tab_keys.index(key)
    st.divider()
    previous_key = tab_keys[index - 1] if index > 0 else None
    next_key = (tab_keys[index + 1]
                if index + 1 < len(tab_keys) else None)
    controls = []
    if previous_key is not None:
        controls.append(
            (f"← Back to {TAB_LABELS[previous_key]}",
             TAB_LABELS[previous_key]))
    if next_key is not None:
        controls.append(
            (f"Continue to {TAB_LABELS[next_key]} →",
             TAB_LABELS[next_key]))
    if not controls:
        return
    columns = st.columns(len(controls))
    for column, (label, target) in zip(columns, controls):
        with column:
            components.html(
                _flow_script(target, label),
                height=_FLOW_HEIGHT, scrolling=False)
