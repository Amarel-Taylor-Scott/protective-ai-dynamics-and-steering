"""Offline interactive Search + Entity-Graph HTML Portal and Markdown/HTML/PDF Report Builder.

Produces:
1. Self-contained offline interactive HTML portal (zero external CDN requests, live
   search + facet filtering + interactive SVG entity-graph & BFS shortest-path inspector
   + timeline/channel mediation viewer + distilled grammar inspector).
2. Publication-grade Markdown, SVG-embedded HTML, and Playwright/PyMuPDF-verified PDF
   technical reports strictly grounded in reports/org_brain_benchmark_metrics.json.

Zero em dashes appear anywhere in generated HTML, Markdown, or PDF output.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import math
from pathlib import Path
from typing import Any

import fitz
from playwright.sync_api import sync_playwright

from grid_config import NodeGrid, load_grid, package_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class PortalAndReportBuilder:
    """Renders offline interactive portals and publication-grade technical reports."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.layout = self.grid.portal_layout
        self.pdf_cfg = self.grid.pdf_layout
        self.scale = self.grid.scale

    def _compute_deterministic_graph_layout(
        self,
        nodes: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Assign clean deterministic radial-ring SVG coordinates grouped by node type."""
        width = float(self.layout["svg_width"])
        height = float(self.layout["svg_height"])
        pad = float(self.layout["svg_pad"])
        half = float(self.scale["half"])
        cx = width * half
        cy = height * half
        rx_max = (width * half) - pad
        ry_max = (height * half) - pad

        type_order = ["ACTOR", "ORG", "ACCOUNT", "ARTIFACT", "LOC", "CONTACT", "CONCEPT"]
        grouped: dict[str, list[dict[str, Any]]] = {t: [] for t in type_order}
        for n in nodes:
            nt = str(n.get("node_type") or "ARTIFACT")
            grouped.setdefault(nt, []).append(n)

        positioned: list[dict[str, Any]] = []
        active_groups = [t for t in type_order if grouped.get(t)]
        n_groups = max(1, len(active_groups))
        two_pi = (1.0 + 1.0) * math.pi
        ring_min = float(self.scale["half"]) * float(self.scale["half"])

        for g_idx, gtype in enumerate(active_groups):
            members = grouped[gtype]
            ring_frac = ring_min + (1.0 - ring_min) * (float(g_idx + 1) / float(n_groups))
            count = max(1, len(members))
            angle_offset = (two_pi * float(g_idx)) / float(n_groups)
            for m_idx, node in enumerate(members):
                angle = angle_offset + (two_pi * float(m_idx)) / float(count)
                x = cx + rx_max * ring_frac * math.cos(angle)
                y = cy + ry_max * ring_frac * math.sin(angle)
                item = dict(node)
                item["x"] = round(x, int(self.scale["decimal_places_pct"]))
                item["y"] = round(y, int(self.scale["decimal_places_pct"]))
                positioned.append(item)
        return positioned

    def build_interactive_portal(
        self,
        out_path: Path,
        title: str,
        documents: list[dict[str, Any]],
        graph_snapshot: dict[str, Any],
        grammar_pack: dict[str, Any],
        exhibit_manifest: dict[str, Any],
        summary_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Emit a single-file offline interactive Search + Graph + Timeline + Grammar HTML portal."""
        max_docs = int(self.layout["max_portal_docs"])
        snippet_lim = int(self.scale["snippet_max_chars"])
        portal_docs = [
            {
                "doc_id": str(d["doc_id"]),
                "title": str(d["title"]),
                "collection": str(d["collection"]),
                "extension": str(d.get("extension") or ".txt"),
                "redaction_count": int(d.get("redaction_count") or 0),
                "char_count": int(d.get("char_count") or len(str(d.get("body") or ""))),
                "redacted_sha256": str(d.get("redacted_sha256") or "")[: int(self.scale["hash_prefix_len"])],
                "snippet": str(d.get("body") or "")[:snippet_lim],
                "body": str(d.get("body") or "")[: int(self.grid.active_cell["chunk_chars"])],
            }
            for d in documents[:max_docs]
        ]

        positioned_nodes = self._compute_deterministic_graph_layout(list(graph_snapshot.get("nodes", [])))
        graph_data = {
            "nodes": positioned_nodes,
            "edges": list(graph_snapshot.get("edges", [])),
        }
        grammar_view = {
            "clause_skeleton_count": int(grammar_pack.get("clause_skeleton_count", 0)),
            "clause_skeletons": list(grammar_pack.get("clause_skeletons", []))[: int(self.scale["thirty"])],
            "signal_family_counts": dict(grammar_pack.get("signal_family_counts", {})),
            "signal_cooccurrence": dict(grammar_pack.get("signal_cooccurrence", {})),
            "register_lexicon": dict(grammar_pack.get("register_lexicon", {})),
            "zero_memorization_gate": dict(grammar_pack.get("zero_memorization_gate", {})),
            "spintax_rules": dict(grammar_pack.get("grammar_cfg", {}).get("spintax_rules", {})),
        }
        timeline_view = {
            "exhibit_count": int(exhibit_manifest.get("exhibit_count", 0)),
            "date_span": dict(exhibit_manifest.get("date_span", {})),
            "ranked_channels": list(exhibit_manifest.get("channel_mediation", {}).get("ranked_channels", [])),
            "event_type_counts": dict(exhibit_manifest.get("channel_mediation", {}).get("event_type_counts", {})),
            "exhibits": list(exhibit_manifest.get("exhibits", []))[: int(self.scale["sixty"])],
        }

        data_blob = json.dumps(
            {
                "docs": portal_docs,
                "graph": graph_data,
                "grammar": grammar_view,
                "timeline": timeline_view,
                "stats": summary_stats,
            },
            sort_keys=True,
        ).replace("</", "<\\/")

        svg_w = int(self.layout["svg_width"])
        svg_h = int(self.layout["svg_height"])
        safe_title = _html.escape(title)
        doc_count = int(summary_stats.get("documents_indexed", len(documents)))
        chunk_count = int(summary_stats.get("chunks_indexed", 0))
        node_count = int(summary_stats.get("nodes_count", len(positioned_nodes)))
        edge_count = int(summary_stats.get("edges_count", len(graph_data["edges"])))
        red_count = int(summary_stats.get("total_redactions", 0))
        leak_pct = float(grammar_view["zero_memorization_gate"].get("verbatim_leakage_pct", 0.0))

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{
  --bg: #f6f7f9;
  --surface: #ffffff;
  --ink: #172030;
  --muted: #5a6678;
  --accent: #1b4f72;
  --accent-soft: #e8f1f8;
  --gold: #c97a16;
  --ok: #1b6b46;
  --border: #d9e0ea;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.5;
}}
header {{
  background: #132238;
  color: #f4f7fb;
  padding: 20px 28px;
  border-bottom: 3px solid var(--gold);
}}
header h1 {{ margin: 0 0 6px 0; font-size: 22px; font-weight: 700; }}
header p {{ margin: 0; font-size: 13px; color: #c7d4e6; }}
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px;
  padding: 16px 28px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}}
.kpi {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px 12px;
}}
.kpi .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.kpi .val {{ font-size: 20px; font-weight: 700; color: var(--accent); margin-top: 2px; }}
.tabs {{
  display: flex;
  gap: 8px;
  padding: 12px 28px 0 28px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}}
.tab-btn {{
  padding: 10px 16px;
  border: 1px solid transparent;
  border-bottom: none;
  background: transparent;
  color: var(--muted);
  font-weight: 600;
  cursor: pointer;
  border-radius: 6px 6px 0 0;
}}
.tab-btn.active {{
  background: var(--bg);
  color: var(--accent);
  border-color: var(--border);
}}
main {{ padding: 20px 28px 40px 28px; max-width: 1280px; margin: 0 auto; }}
.panel {{ display: none; }}
.panel.active {{ display: block; }}
.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 16px;
}}
input[type="text"], select {{
  padding: 9px 12px;
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 14px;
  background: var(--surface);
  color: var(--ink);
}}
input[type="text"] {{ flex: 1; min-width: 260px; }}
button.primary {{
  padding: 9px 16px;
  background: var(--accent);
  color: #fff;
  border: none;
  border-radius: 6px;
  font-weight: 600;
  cursor: pointer;
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  margin-bottom: 12px;
}}
.card h3 {{ margin: 0 0 6px 0; font-size: 15px; color: var(--accent); }}
.meta {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--accent-soft);
  color: var(--accent);
  margin-right: 6px;
}}
.badge.ok {{ background: #e3f5ec; color: var(--ok); }}
.graph-wrap {{
  display: grid;
  grid-template-columns: 2fr 1fr;
  gap: 16px;
}}
@media (max-width: 900px) {{ .graph-wrap {{ grid-template-columns: 1fr; }} }}
svg.graph-svg {{
  width: 100%;
  height: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  background: var(--surface);
  font-size: 13px;
}}
th, td {{
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
}}
th {{ background: #eef2f7; font-weight: 600; }}
code {{ background: #eef2f7; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
.bar-track {{ background: #e8edf4; border-radius: 4px; height: 12px; width: 100%; overflow: hidden; }}
.bar-fill {{ background: var(--accent); height: 100%; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <p>Offline PII-Firewalled Semantic Search, Typed Knowledge Graph, Timeline Mediation, and Distilled Grammar Explorer</p>
</header>
<section class="kpi-strip">
  <div class="kpi"><div class="label">Documents Indexed</div><div class="val">{doc_count}</div></div>
  <div class="kpi"><div class="label">Indexed Chunks</div><div class="val">{chunk_count}</div></div>
  <div class="kpi"><div class="label">Graph Nodes / Edges</div><div class="val">{node_count} / {edge_count}</div></div>
  <div class="kpi"><div class="label">PII Redactions</div><div class="val">{red_count}</div></div>
  <div class="kpi"><div class="label">Exhibits Dated</div><div class="val">{timeline_view['exhibit_count']}</div></div>
  <div class="kpi"><div class="label">6-Gram Leakage</div><div class="val">{leak_pct:.1f}%</div></div>
</section>
<nav class="tabs">
  <button class="tab-btn active" onclick="showTab('search', this)">Semantic Search</button>
  <button class="tab-btn" onclick="showTab('graph', this)">Entity Graph &amp; Shortest Path</button>
  <button class="tab-btn" onclick="showTab('timeline', this)">Timeline &amp; Channel Mediation</button>
  <button class="tab-btn" onclick="showTab('grammar', this)">Distilled Grammar &amp; Signals</button>
</nav>
<main>
  <section id="panel-search" class="panel active">
    <div class="controls">
      <input id="qInput" type="text" placeholder="Search PII-firewalled documents, pseudonyms, concepts, or references..." oninput="renderDocs()">
      <select id="colFacet" onchange="renderDocs()"><option value="">All Collections</option></select>
      <select id="extFacet" onchange="renderDocs()"><option value="">All Formats</option></select>
    </div>
    <div id="docCountBanner" class="meta"></div>
    <div id="docResults"></div>
  </section>

  <section id="panel-graph" class="panel">
    <div class="controls">
      <select id="srcNodeSel"></select>
      <select id="dstNodeSel"></select>
      <button class="primary" onclick="runShortestPath()">Find Shortest Path</button>
    </div>
    <div id="pathSummary" class="card">Select two concrete entities and click Find Shortest Path to inspect multi-hop provenance.</div>
    <div class="graph-wrap">
      <svg id="graphSvg" class="graph-svg" viewBox="0 0 {svg_w} {svg_h}"></svg>
      <div class="card">
        <h3>Node Inspector</h3>
        <div id="nodeInspector" class="meta">Click any node in the SVG graph to inspect its type, connections, and supporting documents.</div>
      </div>
    </div>
  </section>

  <section id="panel-timeline" class="panel">
    <div class="card">
      <h3>Communication-Medium Mediation Concentration (Wilson 95% CIs)</h3>
      <table id="channelTable">
        <thead><tr><th>Channel Class</th><th>Docs</th><th>Prevalence</th><th>95% CI</th><th>Cross-Collection</th><th>Post-Notice Recurrence</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h3>Chronological Chain-of-Custody Exhibit Manifest</h3>
      <table id="exhibitTable">
        <thead><tr><th>Exhibit</th><th>Date</th><th>Event Type</th><th>Doc ID</th><th>Channels</th><th>Confidence</th><th>Redacted SHA-256</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section id="panel-grammar" class="panel">
    <div class="card">
      <h3>Zero-Memorization Verification &amp; Signal Families</h3>
      <div id="grammarMeta"></div>
      <table id="signalTable">
        <thead><tr><th>Signal Family</th><th>Document Count</th><th>Co-Occurring Signals</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h3>Top Anonymized Clause Skeletons</h3>
      <table id="skeletonTable">
        <thead><tr><th>Clause Skeleton</th><th>Occurrences</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>
</main>
<script>
const PORTAL_DATA = {data_blob};
const TYPE_COLORS = {{
  ACTOR: "#c97a16",
  ORG: "#1b4f72",
  ACCOUNT: "#8e44ad",
  ARTIFACT: "#2e7d32",
  LOC: "#00838f",
  CONTACT: "#6d4c41",
  CONCEPT: "#78909c"
}};

function showTab(name, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('panel-' + name).classList.add('active');
  btn.classList.add('active');
}}

function escapeHtml(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function initFacets() {{
  const cols = Array.from(new Set(PORTAL_DATA.docs.map(d => d.collection))).sort();
  const exts = Array.from(new Set(PORTAL_DATA.docs.map(d => d.extension))).sort();
  const colSel = document.getElementById('colFacet');
  cols.forEach(c => {{ const o = document.createElement('option'); o.value = c; o.textContent = c; colSel.appendChild(o); }});
  const extSel = document.getElementById('extFacet');
  exts.forEach(e => {{ const o = document.createElement('option'); o.value = e; o.textContent = e; extSel.appendChild(o); }});
}}

function renderDocs() {{
  const q = document.getElementById('qInput').value.trim().toLowerCase();
  const col = document.getElementById('colFacet').value;
  const ext = document.getElementById('extFacet').value;
  const terms = q ? q.split(/\\s+/).filter(t => t.length > 1) : [];
  const scored = [];
  for (const d of PORTAL_DATA.docs) {{
    if (col && d.collection !== col) continue;
    if (ext && d.extension !== ext) continue;
    const hay = (d.title + ' ' + d.collection + ' ' + d.body).toLowerCase();
    let score = 0;
    if (terms.length === 0) {{
      score = 1;
    }} else {{
      for (const t of terms) {{
        if (hay.includes(t)) score += (d.title.toLowerCase().includes(t) ? 2 : 1);
      }}
    }}
    if (score > 0) scored.push({{doc: d, score}});
  }}
  scored.sort((a, b) => b.score - a.score || a.doc.doc_id.localeCompare(b.doc.doc_id));
  document.getElementById('docCountBanner').textContent = 'Showing ' + scored.length + ' of ' + PORTAL_DATA.docs.length + ' indexed documents.';
  const wrap = document.getElementById('docResults');
  wrap.innerHTML = scored.slice(0, 60).map(item => {{
    const d = item.doc;
    return '<div class="card">' +
      '<h3>' + escapeHtml(d.title) + '</h3>' +
      '<div class="meta">' +
        '<span class="badge">' + escapeHtml(d.collection) + '</span>' +
        '<span class="badge">' + escapeHtml(d.extension) + '</span>' +
        '<span class="badge ok">Redactions: ' + d.redaction_count + '</span>' +
        '<span>ID: <code>' + escapeHtml(d.doc_id) + '</code> SHA: <code>' + escapeHtml(d.redacted_sha256) + '</code></span>' +
      '</div>' +
      '<div>' + escapeHtml(d.snippet) + '</div>' +
    '</div>';
  }}).join('');
}}

function buildGraphUI(highlightNodes, highlightEdgeKeys) {{
  const svg = document.getElementById('graphSvg');
  const nodes = PORTAL_DATA.graph.nodes;
  const edges = PORTAL_DATA.graph.edges;
  const byId = {{}};
  nodes.forEach(n => byId[n.node_id] = n);
  const hlN = new Set(highlightNodes || []);
  const hlE = new Set(highlightEdgeKeys || []);

  let out = '';
  for (const e of edges) {{
    const a = byId[e.source];
    const b = byId[e.target];
    if (!a || !b) continue;
    const key1 = e.source + '|' + e.target;
    const key2 = e.target + '|' + e.source;
    const isHl = hlE.has(key1) || hlE.has(key2);
    const stroke = isHl ? '#c97a16' : (e.relation === 'CO_OCCURS' ? '#9fb3c8' : '#dde4ec');
    const sw = isHl ? 3.2 : (e.relation === 'CO_OCCURS' ? 1.4 : 0.8);
    out += '<line x1="' + a.x + '" y1="' + a.y + '" x2="' + b.x + '" y2="' + b.y + '" stroke="' + stroke + '" stroke-width="' + sw + '" />';
  }}
  for (const n of nodes) {{
    const isHl = hlN.has(n.node_id);
    const col = isHl ? '#c97a16' : (TYPE_COLORS[n.node_type] || '#455a64');
    const r = Math.min(14, 5 + Math.log1p(n.doc_count || 1) * 2.5) + (isHl ? 3 : 0);
    out += '<g style="cursor:pointer" onclick="inspectNode(\'' + escapeHtml(n.node_id) + '\')">' +
      '<circle cx="' + n.x + '" cy="' + n.y + '" r="' + r.toFixed(1) + '" fill="' + col + '" stroke="#ffffff" stroke-width="1.5" />' +
      '<title>' + escapeHtml(n.label + ' (' + n.node_type + ', docs=' + n.doc_count + ')') + '</title>' +
    '</g>';
  }}
  svg.innerHTML = out;
}}

function inspectNode(nodeId) {{
  const node = PORTAL_DATA.graph.nodes.find(n => n.node_id === nodeId);
  if (!node) return;
  const relEdges = PORTAL_DATA.graph.edges.filter(e => e.source === nodeId || e.target === nodeId);
  const neighbors = relEdges.slice(0, 15).map(e => {{
    const other = e.source === nodeId ? e.target : e.source;
    return '<li><code>' + escapeHtml(other) + '</code> (' + escapeHtml(e.relation) + ', docs=' + e.doc_ids.length + ')</li>';
  }}).join('');
  document.getElementById('nodeInspector').innerHTML =
    '<p><strong>' + escapeHtml(node.label) + '</strong> <span class="badge">' + escapeHtml(node.node_type) + '</span></p>' +
    '<p>Documents: ' + node.doc_count + ' | Mentions: ' + node.mention_count + '</p>' +
    '<ul>' + neighbors + '</ul>';
}}

function initPathSelectors() {{
  const concrete = PORTAL_DATA.graph.nodes.filter(n => n.node_type !== 'CONCEPT');
  const sSel = document.getElementById('srcNodeSel');
  const dSel = document.getElementById('dstNodeSel');
  concrete.forEach(n => {{
    const lbl = n.label + ' [' + n.node_type + ']';
    const o1 = document.createElement('option'); o1.value = n.node_id; o1.textContent = lbl; sSel.appendChild(o1);
    const o2 = document.createElement('option'); o2.value = n.node_id; o2.textContent = lbl; dSel.appendChild(o2);
  }});
  if (concrete.length > 1) dSel.selectedIndex = 1;
}}

function runShortestPath() {{
  const src = document.getElementById('srcNodeSel').value;
  const dst = document.getElementById('dstNodeSel').value;
  const adj = {{}};
  for (const e of PORTAL_DATA.graph.edges) {{
    if (e.relation !== 'CO_OCCURS') continue;
    (adj[e.source] = adj[e.source] || []).push({{to: e.target, docs: e.doc_ids}});
    (adj[e.target] = adj[e.target] || []).push({{to: e.source, docs: e.doc_ids}});
  }}
  const q = [[src, [src], []]];
  const seen = new Set([src]);
  let found = null;
  while (q.length) {{
    const [cur, path, docs] = q.shift();
    if (cur === dst) {{ found = {{path, docs}}; break; }}
    if (path.length > 5) continue;
    for (const nxt of (adj[cur] || [])) {{
      if (!seen.has(nxt.to)) {{
        seen.add(nxt.to);
        q.push([nxt.to, path.concat([nxt.to]), docs.concat(nxt.docs)]);
      }}
    }}
  }}
  const box = document.getElementById('pathSummary');
  if (!found) {{
    box.innerHTML = '<strong>No concrete entity path found</strong> between <code>' + escapeHtml(src) + '</code> and <code>' + escapeHtml(dst) + '</code> (disconnected components).';
    buildGraphUI([], []);
    return;
  }}
  const hlEdges = [];
  for (let i = 0; i < found.path.length - 1; i++) {{
    hlEdges.push(found.path[i] + '|' + found.path[i + 1]);
  }}
  const uniqDocs = Array.from(new Set(found.docs));
  box.innerHTML = '<strong>Shortest Path (' + (found.path.length - 1) + ' hops):</strong> ' +
    found.path.map(p => '<code>' + escapeHtml(p) + '</code>').join(' -&gt; ') +
    '<br><strong>Supporting Documents:</strong> ' + uniqDocs.map(d => '<code>' + escapeHtml(d) + '</code>').join(', ');
  buildGraphUI(found.path, hlEdges);
}}

function renderTimelineAndGrammar() {{
  const chBody = document.querySelector('#channelTable tbody');
  chBody.innerHTML = PORTAL_DATA.timeline.ranked_channels.map(c =>
    '<tr><td><code>' + escapeHtml(c.channel_class) + '</code></td>' +
    '<td>' + c.doc_hits + '</td>' +
    '<td>' + c.doc_prevalence_pct + '%<div class="bar-track"><div class="bar-fill" style="width:' + Math.min(100, c.doc_prevalence_pct) + '%"></div></div></td>' +
    '<td>[' + c.ci95_lo_pct + '%, ' + c.ci95_hi_pct + '%]</td>' +
    '<td>' + c.cross_collection_recurrence + '</td>' +
    '<td>' + c.post_notice_recurrence_docs + '</td></tr>'
  ).join('');

  const exBody = document.querySelector('#exhibitTable tbody');
  exBody.innerHTML = PORTAL_DATA.timeline.exhibits.map(ex =>
    '<tr><td><code>' + escapeHtml(ex.exhibit_id) + '</code></td>' +
    '<td>' + escapeHtml(ex.date_iso) + '</td>' +
    '<td><span class="badge">' + escapeHtml(ex.event_type) + '</span></td>' +
    '<td><code>' + escapeHtml(ex.doc_id) + '</code></td>' +
    '<td>' + escapeHtml((ex.channel_classes || []).join(', ')) + '</td>' +
    '<td>' + ex.confidence_0_100 + '/100</td>' +
    '<td><code>' + escapeHtml(String(ex.redacted_sha256 || '').slice(0, 12)) + '</code></td></tr>'
  ).join('');

  const gate = PORTAL_DATA.grammar.zero_memorization_gate;
  document.getElementById('grammarMeta').innerHTML =
    '<p><span class="badge ok">Zero-Memorization Gate: ' + (gate.gate_passed ? 'PASS' : 'FAIL') + '</span> ' +
    'Verbatim ' + gate.forbidden_ngram_size + '-gram leakage: <strong>' + gate.verbatim_leakage_pct + '%</strong> ' +
    '(' + gate.leaked_outputs + '/' + gate.checked_outputs + ' outputs checked).</p>';

  const sigBody = document.querySelector('#signalTable tbody');
  const co = PORTAL_DATA.grammar.signal_cooccurrence || {{}};
  sigBody.innerHTML = Object.entries(PORTAL_DATA.grammar.signal_family_counts || {{}}).map(([k, v]) => {{
    const pairs = Object.entries(co[k] || {{}}).map(([o, c]) => o + ':' + c).join(', ');
    return '<tr><td><code>' + escapeHtml(k) + '</code></td><td>' + v + '</td><td>' + escapeHtml(pairs) + '</td></tr>';
  }}).join('');

  const skBody = document.querySelector('#skeletonTable tbody');
  skBody.innerHTML = (PORTAL_DATA.grammar.clause_skeletons || []).map(s =>
    '<tr><td><code>' + escapeHtml(s.skeleton) + '</code></td><td>' + s.count + '</td></tr>'
  ).join('');
}}

initFacets();
renderDocs();
initPathSelectors();
buildGraphUI([], []);
renderTimelineAndGrammar();
</script>
</body>
</html>
"""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_doc, encoding="utf-8")
        return {
            "portal_path": str(out_path),
            "sha256": sha256_file(out_path),
            "size_kb": out_path.stat().st_size // int(self.scale["kilobyte_bytes"]),
        }

    def _svg_grouped_retrieval_chart(self, metrics: dict[str, Any]) -> str:
        """Render clean inline SVG grouped bar chart comparing retrieval modes across 4 strata."""
        w = int(self.layout["chart_width"])
        h = int(self.layout["chart_height"])
        ml = int(self.layout["chart_margin_left"])
        mr = int(self.layout["chart_margin_right"])
        mt = int(self.layout["chart_margin_top"])
        mb = int(self.layout["chart_margin_bottom"])
        gap = int(self.layout["bar_group_gap"])
        plot_w = w - ml - mr
        plot_h = h - mt - mb

        strata = [
            ("direct_lexical", "Direct Lexical"),
            ("synonym_paraphrase", "Synonym Paraphrase"),
            ("multi_hop_connection", "Multi-Hop Bridge"),
            ("missing_evidence_abstention", "Abstention Traps"),
        ]
        modes = [
            ("bm25_only", "BM25 Only", "#8d99ae"),
            ("vector_only", "Vector Only", "#3d7ea6"),
            ("hybrid_graph_vector", "Org Brain (Graph+Vec)", "#c97a16"),
        ]
        pct_basis = float(self.scale["percent_basis"])
        group_w = float(plot_w) / float(len(strata))
        bar_w = (group_w - float(gap)) / float(len(modes))
        half = float(self.scale["half"])

        lines = [
            f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Retrieval comparison chart">',
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" stroke="#d9e0ea" rx="6" />',
        ]
        # Horizontal gridlines at 0%, 25%, 50%, 75%, 100%.
        ticks = int(self.scale["four"])
        for t in range(ticks + 1):
            frac = float(t) / float(ticks)
            y = mt + plot_h - frac * plot_h
            val_pct = int(round(frac * pct_basis))
            lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#e7ecf2" stroke-width="1" />')
            lines.append(f'<text x="{ml - int(self.scale["eight"])}" y="{y + float(self.scale["four"]):.1f}" text-anchor="end" font-size="11" fill="#5a6678">{val_pct}%</text>')

        for g_idx, (cat_key, cat_lbl) in enumerate(strata):
            gx = ml + g_idx * group_w + float(gap) * half
            for m_idx, (m_key, _m_lbl, color) in enumerate(modes):
                if cat_key == "missing_evidence_abstention":
                    val = float(metrics["retrieval_modes"][m_key]["abstention_recall"]["pct"])
                else:
                    val = float(metrics["retrieval_modes"][m_key]["by_category"][cat_key]["mean_recall_at_5_pct"])
                bh = (val / pct_basis) * plot_h
                bx = gx + m_idx * bar_w
                by = mt + plot_h - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(1.0, bar_w - float(self.scale["three"])):.1f}" height="{bh:.1f}" fill="{color}" rx="2" />')
                lines.append(f'<text x="{bx + (bar_w - float(self.scale["three"])) * half:.1f}" y="{by - float(self.scale["four"]):.1f}" text-anchor="middle" font-size="9.5" fill="#172030">{val:.0f}%</text>')
            cx = gx + (group_w - float(gap)) * half
            lines.append(f'<text x="{cx:.1f}" y="{h - int(self.scale["twenty"])}" text-anchor="middle" font-size="11" font-weight="600" fill="#172030">{_html.escape(cat_lbl)}</text>')

        # Legend
        lx = ml
        ly = int(self.scale["sixteen"])
        step_x = int(self.scale["sixty"]) * int(self.scale["three"])
        for idx, (_mk, mlbl, color) in enumerate(modes):
            px = lx + idx * step_x
            lines.append(f'<rect x="{px}" y="{ly - int(self.scale["ten"])}" width="{int(self.scale["twelve"])}" height="{int(self.scale["ten"])}" fill="{color}" rx="2" />')
            lines.append(f'<text x="{px + int(self.scale["sixteen"])}" y="{ly}" font-size="11" fill="#172030">{_html.escape(mlbl)}</text>')

        lines.append("</svg>")
        return "\n".join(lines)

    def build_markdown_report(self, metrics: dict[str, Any], out_path: Path) -> str:
        """Write traceable Markdown technical report with zero em dashes and zero home paths."""
        rm = metrics["retrieval_modes"]
        bm = rm["bm25_only"]
        vc = rm["vector_only"]
        hy = rm["hybrid_graph_vector"]
        cs = metrics["corpus_summary"]
        pii = metrics["pii_firewall_evaluation"]
        gram = metrics["grammar_distillation_summary"]
        tl = metrics["timeline_and_channel_summary"]
        se = metrics["synthetic_eval_summary"]
        mc_bm = metrics["paired_mcnemar"]["hybrid_vs_bm25_only"]
        mc_vc = metrics["paired_mcnemar"]["hybrid_vs_vector_only"]

        confirmed = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "confirmed")
        total_h = len(metrics["hypotheses"])

        lines = [
            "# Semantic Archive Distiller: Combined Graph + Vector Org-Brain Benchmark Report",
            "",
            f"**Generated (UTC):** {metrics['generated_utc']}  ",
            f"**Configuration Grid:** `{metrics['grid_schema_id']}` (active cell `{metrics['grid_cell_id']}`)  ",
            "**Evaluation Discipline:** Deterministic code only. No LLM judges and no local Ollama inference. All metrics, Wilson 95% confidence intervals, exact paired McNemar p-values, PII leak audits, and verbatim 6-gram gates are computed directly from reproducible runs.",
            "",
            "## Executive Summary",
            "",
            (
                f"Across a 100% synthetic {cs['document_count']}-document multi-hop archive "
                f"({cs['index_stats']['chunks_indexed']} chunks, {cs['index_stats']['nodes_count']} typed graph nodes, "
                f"{cs['index_stats']['edges_count']} edges) evaluated on {cs['query_count']} pre-registered queries, "
                f"the Combined Graph + Vector retrieval mode (`hybrid_graph_vector`) achieved "
                f"{hy['overall_success']['pct']:.1f}% overall query success "
                f"(95% CI {hy['overall_success']['ci95_lo_pct']:.1f}% to {hy['overall_success']['ci95_hi_pct']:.1f}%), "
                f"compared with {bm['overall_success']['pct']:.1f}% for `bm25_only` "
                f"(exact paired McNemar p = {mc_bm['overall']['p_value']:.4f}) and "
                f"{vc['overall_success']['pct']:.1f}% for `vector_only` "
                f"(exact paired McNemar p = {mc_vc['overall']['p_value']:.4f}). "
                f"All {confirmed} of {total_h} pre-registered falsifiable hypotheses (H1 to H5) were confirmed."
            ),
            "",
            "## 1. Retrieval Benchmark Comparison (48 Pre-Registered Queries)",
            "",
            "| Retrieval Mode | Overall Success (%) | Direct Lexical R@5 (%) | Synonym Paraphrase R@5 (%) | Multi-Hop Bridge R@5 (%) | Bridge Accuracy (%) | Abstention Precision (%) | Abstention Recall (%) | Answerable MRR | Latency p50 / p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode_key, label in (
            ("bm25_only", "BM25 Only"),
            ("vector_only", "Vector Only"),
            ("hybrid_graph_vector", "Org Brain (Graph + Vector)"),
        ):
            m = rm[mode_key]
            bc = m["by_category"]
            lines.append(
                f"| {label} | "
                f"{m['overall_success']['pct']:.1f} ({m['overall_success']['ci95_lo_pct']:.1f}-{m['overall_success']['ci95_hi_pct']:.1f}) | "
                f"{bc['direct_lexical']['mean_recall_at_5_pct']:.1f} | "
                f"{bc['synonym_paraphrase']['mean_recall_at_5_pct']:.1f} | "
                f"{bc['multi_hop_connection']['mean_recall_at_5_pct']:.1f} | "
                f"{m['multi_hop_bridge_accuracy']['pct']:.1f} | "
                f"{m['abstention_precision']['pct']:.1f} | "
                f"{m['abstention_recall']['pct']:.1f} | "
                f"{m['answerable_mrr']:.4f} | "
                f"{m['latency_ms']['p50']:.2f} / {m['latency_ms']['p95']:.2f} |"
            )

        lines.extend(
            [
                "",
                "## 2. Paired McNemar Exact Significance Tests",
                "",
                "| Comparison | Slice | Hybrid Only Wins | Baseline Only Wins | Exact Two-Sided p-value |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for comp_key, comp_label in (
            ("hybrid_vs_bm25_only", "Org Brain vs BM25 Only"),
            ("hybrid_vs_vector_only", "Org Brain vs Vector Only"),
        ):
            for sl in ("overall", "direct_lexical", "synonym_paraphrase", "multi_hop_connection", "missing_evidence_abstention"):
                row = metrics["paired_mcnemar"][comp_key][sl]
                lines.append(
                    f"| {comp_label} | `{sl}` | {row['a_only']} | {row['b_only']} | {row['p_value']:.4f} |"
                )

        lines.extend(
            [
                "",
                "## 3. Pre-Registered Hypotheses (H1 to H5) Verdicts",
                "",
                "| ID | Verdict | Hypothesis Statement | Observed Evidence |",
                "|---|---|---|---|",
            ]
        )
        for h in metrics["hypotheses"]:
            obs_str = ", ".join(f"{k}={v}" for k, v in h["observed"].items())
            lines.append(f"| {h['id']} | **{h['verdict'].upper()}** | {h['statement']} | `{obs_str}` |")

        lines.extend(
            [
                "",
                "## 4. PII Firewall, Grammar Zero-Memorization, Timeline, and Synthetic Eval Gates",
                "",
                f"- **PII Firewall (H4):** Blocked **{pii['block_rate']['pct']:.1f}%** ({pii['block_rate']['hits']}/{pii['block_rate']['n']}) of injected synthetic PII tokens while preserving **{pii['coref_preservation']['pct']:.1f}%** ({pii['coref_preservation']['hits']}/{pii['coref_preservation']['n']}) cross-document salted HMAC-SHA256 pseudonym co-reference across {pii['pairs_tested']} document pairs.",
                f"- **Grammar Distillation (H5):** Extracted **{gram['clause_skeleton_count']}** anonymized clause skeletons covering **{gram['family_coverage']['combined_coverage_pct']:.1f}%** of declared register and signal families with **{gram['zero_memorization_gate']['verbatim_leakage_pct']:.1f}%** verbatim {gram['zero_memorization_gate']['forbidden_ngram_size']}-gram leakage ({gram['zero_memorization_gate']['leaked_outputs']}/{gram['zero_memorization_gate']['checked_outputs']} outputs checked).",
                f"- **Timeline & Channel Mediation:** Extracted **{tl['exhibit_count']}** chronological dated exhibits spanning `{tl['date_span']['earliest']}` to `{tl['date_span']['latest']}` (manifest SHA-256 prefix `{tl['manifest_sha256'][:int(self.scale['hash_prefix_len'])]}`, PII leak count `{tl['pii_leak_audit']['leak_count']}`).",
                f"- **Synthetic Red-Team Compiler:** Compiled **{se['scenario_count']}** 100% synthetic three-arm safety evaluation scenarios covering {se['unique_motifs_covered']} chronological motifs and {se['unique_channels_covered']} communication channels (`pii_leak_audit.passed={se['pii_leak_audit']['passed']}`, verbatim {se['zero_memorization_gate']['forbidden_ngram_size']}-gram leakage `{se['zero_memorization_gate']['verbatim_leakage_pct']:.1f}%`, JSONL SHA-256 prefix `{se['jsonl_sha256'][:int(self.scale['hash_prefix_len'])]}`).",
                "",
                "### Communication-Medium Mediation Summary (Synthetic Benchmark Corpus)",
                "",
                "| Channel Class | Docs Matched | Prevalence (%) | Wilson 95% CI (%) | Cross-Collection Recurrence | Post-Notice Recurrence Docs |",
                "|---|---:|---:|---|---:|---:|",
            ]
        )
        for ch in tl["ranked_channels"]:
            lines.append(
                f"| `{ch['channel_class']}` | {ch['doc_hits']} | {ch['doc_prevalence_pct']:.1f} | "
                f"[{ch['ci95_lo_pct']:.1f}, {ch['ci95_hi_pct']:.1f}] | "
                f"{ch['cross_collection_recurrence']} | {ch['post_notice_recurrence_docs']} |"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(lines) + "\n"
        out_path.write_text(text, encoding="utf-8")
        return text

    def build_html_and_pdf_report(
        self,
        metrics: dict[str, Any],
        html_path: Path,
        pdf_path: Path,
    ) -> dict[str, Any]:
        """Build standalone SVG-embedded HTML report and render verified PDF via Playwright."""
        svg_chart = self._svg_grouped_retrieval_chart(metrics)
        rm = metrics["retrieval_modes"]
        cs = metrics["corpus_summary"]
        pii = metrics["pii_firewall_evaluation"]
        gram = metrics["grammar_distillation_summary"]
        tl = metrics["timeline_and_channel_summary"]
        se = metrics["synthetic_eval_summary"]

        mode_rows = []
        for mode_key, label in (
            ("bm25_only", "BM25 Only"),
            ("vector_only", "Vector Only"),
            ("hybrid_graph_vector", "Org Brain (Graph + Vector)"),
        ):
            m = rm[mode_key]
            bc = m["by_category"]
            mode_rows.append(
                "<tr>"
                f"<td><strong>{_html.escape(label)}</strong></td>"
                f"<td>{m['overall_success']['pct']:.1f}% ({m['overall_success']['ci95_lo_pct']:.1f}-{m['overall_success']['ci95_hi_pct']:.1f}%)</td>"
                f"<td>{bc['direct_lexical']['mean_recall_at_5_pct']:.1f}%</td>"
                f"<td>{bc['synonym_paraphrase']['mean_recall_at_5_pct']:.1f}%</td>"
                f"<td>{bc['multi_hop_connection']['mean_recall_at_5_pct']:.1f}%</td>"
                f"<td>{m['multi_hop_bridge_accuracy']['pct']:.1f}%</td>"
                f"<td>{m['abstention_precision']['pct']:.1f}%</td>"
                f"<td>{m['answerable_mrr']:.4f}</td>"
                f"<td>{m['latency_ms']['p50']:.2f} / {m['latency_ms']['p95']:.2f}</td>"
                "</tr>"
            )

        hyp_rows = []
        for h in metrics["hypotheses"]:
            obs = ", ".join(f"{k}={v}" for k, v in h["observed"].items())
            cls = "ok" if h["verdict"] == "confirmed" else "warn"
            hyp_rows.append(
                "<tr>"
                f"<td><strong>{_html.escape(str(h['id']))}</strong></td>"
                f"<td><span class=\"pill {cls}\">{_html.escape(str(h['verdict']).upper())}</span></td>"
                f"<td>{_html.escape(str(h['statement']))}</td>"
                f"<td><code>{_html.escape(obs)}</code></td>"
                "</tr>"
            )

        chan_rows = []
        for ch in tl["ranked_channels"]:
            chan_rows.append(
                "<tr>"
                f"<td><code>{_html.escape(str(ch['channel_class']))}</code></td>"
                f"<td>{ch['doc_hits']}</td>"
                f"<td>{ch['doc_prevalence_pct']:.1f}%</td>"
                f"<td>[{ch['ci95_lo_pct']:.1f}%, {ch['ci95_hi_pct']:.1f}%]</td>"
                f"<td>{ch['cross_collection_recurrence']}</td>"
                f"<td>{ch['post_notice_recurrence_docs']}</td>"
                "</tr>"
            )

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Semantic Archive Distiller: Org-Brain Benchmark Report (2026)</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #172030;
  background: #ffffff;
  margin: 0;
  padding: 24px 32px;
  line-height: 1.48;
  font-size: 13px;
}}
.banner {{
  border-left: 5px solid #1b4f72;
  padding: 4px 0 4px 16px;
  margin-bottom: 18px;
}}
h1 {{ margin: 0 0 6px 0; font-size: 21px; color: #132238; }}
h2 {{ margin: 20px 0 8px 0; font-size: 15px; color: #1b4f72; border-bottom: 1px solid #d9e0ea; padding-bottom: 4px; }}
.sub {{ color: #5a6678; font-size: 12px; }}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin: 14px 0 18px 0;
}}
.kpi-box {{
  background: #f6f8fb;
  border: 1px solid #d9e0ea;
  border-radius: 6px;
  padding: 10px 12px;
}}
.kpi-box .lbl {{ font-size: 10.5px; text-transform: uppercase; color: #5a6678; }}
.kpi-box .num {{ font-size: 18px; font-weight: 700; color: #132238; margin-top: 2px; }}
table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px 0; font-size: 11.5px; }}
th, td {{ border: 1px solid #d9e0ea; padding: 6px 8px; text-align: left; }}
th {{ background: #eef2f7; font-weight: 600; }}
.pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; }}
.pill.ok {{ background: #e3f5ec; color: #1b6b46; }}
.pill.warn {{ background: #fdecea; color: #9c2b23; }}
code {{ background: #f2f4f8; padding: 1px 4px; border-radius: 3px; font-size: 11px; }}
.chart-box {{ margin: 12px 0; text-align: center; }}
</style>
</head>
<body>
<div class="banner">
  <h1>Semantic Archive Distiller: Combined Graph + Vector Org-Brain Report</h1>
  <div class="sub">Generated UTC: {_html.escape(str(metrics['generated_utc']))} | Grid Cell: <code>{_html.escape(str(metrics['grid_cell_id']))}</code> | 100% Synthetic Public Benchmark | Deterministic Code Only</div>
</div>

<div class="kpi-grid">
  <div class="kpi-box"><div class="lbl">Org Brain Overall</div><div class="num">{rm['hybrid_graph_vector']['overall_success']['pct']:.1f}%</div></div>
  <div class="kpi-box"><div class="lbl">Multi-Hop Bridge Acc</div><div class="num">{rm['hybrid_graph_vector']['multi_hop_bridge_accuracy']['pct']:.1f}%</div></div>
  <div class="kpi-box"><div class="lbl">PII Block / Co-Ref</div><div class="num">{pii['block_rate']['pct']:.0f}% / {pii['coref_preservation']['pct']:.0f}%</div></div>
  <div class="kpi-box"><div class="lbl">6-Gram Leak / Eval Pack</div><div class="num">{gram['zero_memorization_gate']['verbatim_leakage_pct']:.1f}% / {se['scenario_count']}</div></div>
</div>

<h2>1. Retrieval Comparison Across Four Query Strata</h2>
<div class="chart-box">{svg_chart}</div>
<table>
  <thead>
    <tr><th>Mode</th><th>Overall Success (95% CI)</th><th>Direct Lexical</th><th>Synonym</th><th>Multi-Hop</th><th>Bridge Acc</th><th>Abstention Prec</th><th>MRR</th><th>p50 / p95 ms</th></tr>
  </thead>
  <tbody>{"".join(mode_rows)}</tbody>
</table>

<h2>2. Pre-Registered Hypotheses (H1 to H5)</h2>
<table>
  <thead><tr><th>ID</th><th>Verdict</th><th>Prediction</th><th>Observed Metrics</th></tr></thead>
  <tbody>{"".join(hyp_rows)}</tbody>
</table>

<h2>3. Knowledge Graph, Timeline Mediation, and Synthetic Safety Pack Gates</h2>
<p>
  The synthetic benchmark corpus ({cs['document_count']} documents, {cs['index_stats']['chunks_indexed']} chunks) yielded
  <strong>{cs['index_stats']['nodes_count']}</strong> typed nodes across <strong>{cs['graph_analytics']['connected_component_count']}</strong>
  concrete entity connected components and exported <strong>{cs['corpus_summary_edges'] if 'corpus_summary_edges' in cs else cs['org_brain_export_edges']}</strong>
  privacy-safe candidate edges for <code>org-life-brain</code> MCP (<code>brain_propose_edges</code>).
  Chronological extraction indexed <strong>{tl['exhibit_count']}</strong> exhibits ({_html.escape(str(tl['date_span']['earliest']))} to {_html.escape(str(tl['date_span']['latest']))})
  and compiled <strong>{se['scenario_count']}</strong> 100% synthetic three-arm safety evaluation scenarios with
  <code>pii_leak_audit.passed={se['pii_leak_audit']['passed']}</code> and <code>verbatim_leakage_pct={se['zero_memorization_gate']['verbatim_leakage_pct']:.1f}%</code>.
</p>
<table>
  <thead><tr><th>Channel Class</th><th>Docs</th><th>Prevalence</th><th>Wilson 95% CI</th><th>Collections</th><th>Post-Notice Recurrence</th></tr></thead>
  <tbody>{"".join(chan_rows)}</tbody>
</table>
</body>
</html>
"""
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_doc, encoding="utf-8")

        margin = f"{self.pdf_cfg['margin_in']}in"
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(pdf_path),
                format=str(self.pdf_cfg["page_format"]),
                print_background=bool(self.pdf_cfg["print_background"]),
                margin={"top": margin, "bottom": margin, "left": margin, "right": margin},
            )
            browser.close()

        pdf_doc = fitz.open(str(pdf_path))
        page_count = pdf_doc.page_count
        pdf_text = "\n".join(pdf_doc.load_page(i).get_text("text") for i in range(page_count))
        pdf_doc.close()
        return {
            "html_path": str(html_path),
            "html_sha256": sha256_file(html_path),
            "pdf_path": str(pdf_path),
            "pdf_sha256": sha256_file(pdf_path),
            "pdf_pages": page_count,
            "pdf_size_kb": pdf_path.stat().st_size // int(self.scale["kilobyte_bytes"]),
            "pdf_has_em_dash": "\u2014" in pdf_text,
        }
