"""Open-Semantic-Search-style SQLite FTS5 + dense semantic vector + typed knowledge graph store.

Supports three benchmarkable retrieval modes:
- bm25_only: pure SQLite FTS5 BM25 lexical ranking
- vector_only: TF-IDF + TruncatedSVD + declarative concept-space dense cosine retrieval
- hybrid_graph_vector: Reciprocal Rank Fusion (RRF) + multi-hop entity-graph traversal,
  shortest-path bridge elevation, and entity/path abstention gating.

Also exports privacy-safe candidate edges aligned with the org-life-brain MCP
brain_propose_edges schema via export_org_brain_payload().
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from pii_firewall import PiiFirewall, canonicalize_text

TOKEN_RE = re.compile(r"[A-Za-z0-9_\[-\]]+")
FTS_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
PSEUDONYM_TYPED_RE = re.compile(r"\[(ACTOR|EMAIL|PHONE|ID|ACCT)_([0-9a-f]+)\]")
STRUCT_REF_RE = re.compile(r"\b(?:LEDGER|DOCK|REF|CASE|EXH|VOUCH)-[A-Z0-9-]+\b")
CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-z]+(?:-[A-Z][a-z]+)?(?:\s+[A-Z][a-z]+(?:-[A-Z][a-z]+)?){1,4}\b")
LINK_QUERY_CUES = (
    "connect",
    "connected",
    "connection",
    "link",
    "linked",
    "bridge",
    "trace",
    "path",
    "between",
    "through",
    "shared",
)
CONCRETE_NODE_TYPES = ("ACTOR", "ORG", "LOC", "ACCOUNT", "ARTIFACT", "CONTACT")


@dataclass
class SearchHit:
    """One ranked document result returned by the semantic graph store."""

    doc_id: str
    title: str
    collection: str
    score: float
    snippet: str
    bm25_rank: int | None = None
    vector_rank: int | None = None
    graph_boost: float = 0.0
    matched_entities: list[str] = field(default_factory=list)


@dataclass
class SearchResponse:
    """Full response returned by SemanticGraphStore.search()."""

    query: str
    redacted_query: str
    mode: str
    hits: list[SearchHit]
    abstained: bool
    abstention_reason: str
    latency_ms: float
    resolved_query_entities: list[str] = field(default_factory=list)
    unresolved_query_entities: list[str] = field(default_factory=list)
    shortest_paths: list[dict[str, Any]] = field(default_factory=list)


class SemanticGraphStore:
    """PII-firewalled SQLite FTS5 + dense vector + typed knowledge graph index."""

    def __init__(
        self,
        db_path: Path,
        grid: NodeGrid | None = None,
        taxonomy: dict[str, Any] | None = None,
        firewall: PiiFirewall | None = None,
        root: Path | None = None,
    ) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.taxonomy = taxonomy or load_json_pack("signal_taxonomy.json", self.root)
        self.firewall = firewall or PiiFirewall(grid=self.grid, taxonomy=self.taxonomy, root=self.root)
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cell = self.grid.active_cell
        self.weights = self.grid.retrieval_weights
        self.scale = self.grid.scale
        self.graph_cfg = self.grid.graph

        lex = self.taxonomy.get("pii_lexicons", {})
        self._org_suffixes = {str(w).lower() for w in lex.get("org_suffix_tokens", [])}
        self._loc_suffixes = {str(w).lower() for w in lex.get("location_suffix_tokens", [])}
        self._non_person = {str(w).lower() for w in lex.get("non_person_tokens", [])}
        self._concept_clusters: dict[str, list[str]] = {
            str(k): [str(t).lower() for t in v]
            for k, v in self.taxonomy.get("concept_clusters", {}).items()
        }
        self._concept_keys: list[str] = sorted(self._concept_clusters.keys())

        # In-memory vector artifacts & adjacency loaded/built on index or load.
        self._doc_ids: list[str] = []
        self._doc_meta: dict[str, dict[str, Any]] = {}
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._doc_dense_matrix: np.ndarray | None = None
        self._concept_idf: np.ndarray | None = None
        self._adj_concrete: dict[str, list[tuple[str, float, list[str]]]] = defaultdict(list)
        self._adj_all: dict[str, list[tuple[str, float, list[str]]]] = defaultdict(list)
        self._node_info: dict[str, dict[str, Any]] = {}
        self._node_docs: dict[str, set[str]] = defaultdict(set)
        self._doc_nodes_map: dict[str, set[str]] = defaultdict(set)
        self._label_to_node_id: dict[str, str] = {}

        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    raw_sha256 TEXT NOT NULL,
                    redacted_sha256 TEXT NOT NULL,
                    redaction_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    body TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    concepts_json TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    title,
                    collection,
                    text,
                    tokenize = 'porter unicode61'
                );
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    doc_count INTEGER NOT NULL,
                    mention_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL,
                    doc_ids_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, relation)
                );
                CREATE TABLE IF NOT EXISTS doc_nodes (
                    doc_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    PRIMARY KEY (doc_id, node_id)
                );
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def _chunk_text(self, text: str) -> list[str]:
        chunk_size = int(self.cell["chunk_chars"])
        overlap = int(self.cell["chunk_overlap_chars"])
        step = max(1, chunk_size - overlap)
        if len(text) <= chunk_size:
            return [text]
        out: list[str] = []
        pos = 0
        while pos < len(text):
            piece = text[pos : pos + chunk_size].strip()
            if piece:
                out.append(piece)
            if pos + chunk_size >= len(text):
                break
            pos += step
        return out

    def _normalize_node_id(self, node_type: str, label: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        return f"{node_type}:{slug}"

    def extract_entities(self, redacted_text: str) -> list[tuple[str, str, str]]:
        """Extract typed concrete entities (node_id, node_type, label) from redacted text."""
        found: dict[str, tuple[str, str]] = {}
        max_ent = int(self.graph_cfg["max_entities_per_chunk"])
        min_len = int(self.graph_cfg["min_entity_len"])

        for m in PSEUDONYM_TYPED_RE.finditer(redacted_text):
            tag = m.group(1)
            token = m.group(0)
            ntype = "CONTACT" if tag in ("EMAIL", "PHONE") else ("ACCOUNT" if tag == "ACCT" else ("ARTIFACT" if tag == "ID" else "ACTOR"))
            nid = self._normalize_node_id(ntype, token)
            found[nid] = (ntype, token)

        for m in STRUCT_REF_RE.finditer(redacted_text):
            tok = m.group(0).upper()
            nid = self._normalize_node_id("ARTIFACT", tok)
            found[nid] = ("ARTIFACT", tok)

        for m in CAP_ENTITY_RE.finditer(redacted_text):
            span = m.group(0).strip()
            words = span.split()
            low_words = [w.lower() for w in words]
            if len(span) < min_len:
                continue
            if low_words[-1] in self._org_suffixes:
                # Trim leading non-entity query verbs or articles if present.
                while len(words) > int(self.scale["two"]) and words[0].lower() in ("which", "find", "show", "how", "trace", "locate", "retrieve", "the", "for", "at", "by", "of", "in", "to"):
                    words = words[1:]
                clean = " ".join(words)
                nid = self._normalize_node_id("ORG", clean)
                found[nid] = ("ORG", clean)
            elif low_words[-1] in self._loc_suffixes:
                while len(words) > int(self.scale["two"]) and words[0].lower() in ("which", "find", "show", "how", "trace", "locate", "retrieve", "the", "for", "at", "by", "of", "in", "to"):
                    words = words[1:]
                clean = " ".join(words)
                # Skip single generic words or cluster headers that look like locations unless multi-word.
                if len(clean.split()) >= int(self.scale["two"]):
                    nid = self._normalize_node_id("LOC", clean)
                    found[nid] = ("LOC", clean)

        ordered = [(nid, val[0], val[1]) for nid, val in sorted(found.items())]
        return ordered[:max_ent]

    def extract_concepts(self, redacted_text: str) -> list[str]:
        """Extract declarative concept cluster labels matched in text."""
        low = redacted_text.lower()
        hits: list[str] = []
        for cname in self._concept_keys:
            terms = self._concept_clusters[cname]
            if any(term in low for term in terms):
                hits.append(cname)
        return hits

    def _concept_vector_for_text(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.zeros(len(self._concept_keys), dtype=np.float64)
        for idx, cname in enumerate(self._concept_keys):
            terms = self._concept_clusters[cname]
            score = 0.0
            for term in terms:
                if term in low:
                    # Multi-word phrases carry higher semantic specificity than single tokens.
                    weight = float(self.scale["two"]) if " " in term else 1.0
                    score += weight
            if score > 0.0:
                vec[idx] = math.log1p(score)
        return vec

    def index_documents(
        self,
        raw_docs: list[dict[str, Any]],
        pseudonymize_titles: bool = False,
    ) -> dict[str, Any]:
        """PII-firewall, chunk, FTS5-index, vectorize, and build the entity-concept graph."""
        t0 = time.monotonic()
        total_redactions = 0
        redactions_by_type: Counter[str] = Counter()
        doc_records: list[dict[str, Any]] = []
        chunk_records: list[dict[str, Any]] = []

        node_doc_sets: dict[str, set[str]] = defaultdict(set)
        node_mentions: Counter[str] = Counter()
        node_meta: dict[str, tuple[str, str]] = {}
        edge_docs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        doc_node_rows: list[tuple[str, str, str]] = []

        for item in raw_docs:
            doc_id = str(item["doc_id"])
            raw_title = str(item.get("title") or doc_id)
            raw_collection = str(item.get("collection") or "default")
            ext = str(item.get("extension") or ".txt")
            raw_body = str(item.get("text") or "")

            title_res = self.firewall.redact_text(raw_title)
            safe_title = (
                self.firewall.pseudonymize_path_label(raw_title, strict_hash_leaf=True)
                if pseudonymize_titles
                else title_res.redacted_text
            )
            col_res = self.firewall.redact_text(raw_collection)
            body_res = self.firewall.redact_text(raw_body)

            if bool(self.cell["strict_pii_fail_closed"]):
                audit = self.firewall.verify_zero_leaks(body_res.redacted_text)
                if not audit.passed:
                    # Scrub any surviving digit runs conservatively before failing closed.
                    scrubbed = re.sub(r"\b\d{6,}\b", "[ID_SCRUBBED]", body_res.redacted_text)
                    body_res.redacted_text = scrubbed
                    body_res.redacted_sha256 = hashlib.sha256(scrubbed.encode("utf-8")).hexdigest()

            doc_red_count = title_res.total_redactions + col_res.total_redactions + body_res.total_redactions
            total_redactions += doc_red_count
            for k, v in title_res.counts_by_type.items():
                redactions_by_type[k] += v
            for k, v in body_res.counts_by_type.items():
                redactions_by_type[k] += v

            raw_sha = str(item.get("raw_sha256") or body_res.raw_sha256)
            doc_records.append(
                {
                    "doc_id": doc_id,
                    "title": safe_title,
                    "collection": col_res.redacted_text,
                    "extension": ext,
                    "raw_sha256": raw_sha,
                    "redacted_sha256": body_res.redacted_sha256,
                    "redaction_count": doc_red_count,
                    "char_count": len(body_res.redacted_text),
                    "body": body_res.redacted_text,
                }
            )

            doc_concrete_nodes: list[str] = []
            doc_concept_nodes: list[str] = []
            chunks = self._chunk_text(body_res.redacted_text)
            for c_idx, c_text in enumerate(chunks):
                chunk_id = f"{doc_id}::c{c_idx}"
                ents = self.extract_entities(f"{safe_title}\n{c_text}")
                concepts = self.extract_concepts(f"{safe_title}\n{col_res.redacted_text}\n{c_text}")
                ent_ids: list[str] = []
                chunk_concept_ids: list[str] = []
                for nid, ntype, label in ents:
                    node_meta[nid] = (ntype, label)
                    node_doc_sets[nid].add(doc_id)
                    node_mentions[nid] += 1
                    ent_ids.append(nid)
                    doc_concrete_nodes.append(nid)
                for cname in concepts:
                    cid = self._normalize_node_id("CONCEPT", cname)
                    node_meta[cid] = ("CONCEPT", cname)
                    node_doc_sets[cid].add(doc_id)
                    node_mentions[cid] += 1
                    chunk_concept_ids.append(cid)
                    doc_concept_nodes.append(cid)
                uniq_chunk_ents = sorted(set(ent_ids))
                uniq_chunk_concepts = sorted(set(chunk_concept_ids))
                # Build chunk-scoped concrete entity co-occurrence edges (avoids quadratic blowup on long PDFs).
                for i in range(len(uniq_chunk_ents)):
                    for j in range(i + 1, len(uniq_chunk_ents)):
                        u, v = uniq_chunk_ents[i], uniq_chunk_ents[j]
                        edge_docs[(u, v, "CO_OCCURS")].add(doc_id)
                for u in uniq_chunk_ents:
                    for cid in uniq_chunk_concepts:
                        edge_docs[(u, cid, "ASSOCIATED_SIGNAL")].add(doc_id)
                chunk_records.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "chunk_index": c_idx,
                        "title": safe_title,
                        "collection": col_res.redacted_text,
                        "text": c_text,
                        "entities": uniq_chunk_ents,
                        "concepts": sorted(set(concepts)),
                    }
                )

            uniq_concrete = sorted(set(doc_concrete_nodes))
            uniq_concepts = sorted(set(doc_concept_nodes))
            for nid in uniq_concrete:
                doc_node_rows.append((doc_id, nid, node_meta[nid][0]))
            for cid in uniq_concepts:
                doc_node_rows.append((doc_id, cid, "CONCEPT"))

        with self._connect() as conn:
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM nodes")
            conn.execute("DELETE FROM edges")
            conn.execute("DELETE FROM doc_nodes")
            conn.execute("DELETE FROM metadata")

            conn.executemany(
                """
                INSERT INTO documents
                (doc_id, title, collection, extension, raw_sha256, redacted_sha256, redaction_count, char_count, body)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d["doc_id"],
                        d["title"],
                        d["collection"],
                        d["extension"],
                        d["raw_sha256"],
                        d["redacted_sha256"],
                        d["redaction_count"],
                        d["char_count"],
                        d["body"],
                    )
                    for d in doc_records
                ],
            )
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, entities_json, concepts_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        c["chunk_index"],
                        c["text"],
                        json.dumps(c["entities"]),
                        json.dumps(c["concepts"]),
                    )
                    for c in chunk_records
                ],
            )
            conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, doc_id, title, collection, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (c["chunk_id"], c["doc_id"], c["title"], c["collection"], c["text"])
                    for c in chunk_records
                ],
            )
            conn.executemany(
                """
                INSERT INTO nodes (node_id, node_type, label, doc_count, mention_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (nid, node_meta[nid][0], node_meta[nid][1], len(node_doc_sets[nid]), node_mentions[nid])
                    for nid in sorted(node_meta.keys())
                ],
            )
            edge_rows: list[tuple[str, str, str, float, str]] = []
            co_w = float(self.graph_cfg["cooccur_edge_weight"])
            sig_w = float(self.graph_cfg["signal_edge_weight"])
            for (u, v, rel), dset in sorted(edge_docs.items()):
                base_w = co_w if rel == "CO_OCCURS" else sig_w
                w = round(base_w * math.log1p(float(len(dset))), int(self.scale["decimal_places_rate"]))
                edge_rows.append((u, v, rel, w, json.dumps(sorted(dset))))
            conn.executemany(
                """
                INSERT INTO edges (source_id, target_id, relation, weight, doc_ids_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                edge_rows,
            )
            conn.executemany(
                "INSERT OR IGNORE INTO doc_nodes (doc_id, node_id, node_type) VALUES (?, ?, ?)",
                doc_node_rows,
            )
            now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            meta_pairs = [
                ("built_utc", now_utc),
                ("grid_schema_id", self.grid.schema_id),
                ("grid_cell_id", str(self.cell["cell_id"])),
                ("total_redactions", str(total_redactions)),
                ("redactions_by_type", json.dumps(dict(sorted(redactions_by_type.items())))),
            ]
            conn.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", meta_pairs)

        self.load_memory_indexes()
        elapsed_ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
        return {
            "documents_indexed": len(doc_records),
            "chunks_indexed": len(chunk_records),
            "nodes_count": len(node_meta),
            "edges_count": len(edge_docs),
            "total_redactions": total_redactions,
            "redactions_by_type": dict(sorted(redactions_by_type.items())),
            "index_ms": round(elapsed_ms, int(self.scale["decimal_places_ms"])),
        }

    def load_memory_indexes(self) -> None:
        """Load SQLite documents & graph into RAM and fit dense TF-IDF/SVD + concept vectors."""
        self._doc_ids = []
        self._doc_meta = {}
        self._adj_concrete = defaultdict(list)
        self._adj_all = defaultdict(list)
        self._node_info = {}
        self._node_docs = defaultdict(set)
        self._doc_nodes_map = defaultdict(set)
        self._label_to_node_id = {}

        corpus_texts: list[str] = []
        with self._connect() as conn:
            for row in conn.execute("SELECT * FROM documents ORDER BY doc_id"):
                did = str(row["doc_id"])
                self._doc_ids.append(did)
                self._doc_meta[did] = dict(row)
                corpus_texts.append(f"{row['title']} {row['collection']} {row['body']}")

            for row in conn.execute("SELECT * FROM nodes ORDER BY node_id"):
                nid = str(row["node_id"])
                info = dict(row)
                self._node_info[nid] = info
                self._label_to_node_id[str(row["label"]).lower()] = nid

            for row in conn.execute("SELECT * FROM doc_nodes"):
                did = str(row["doc_id"])
                nid = str(row["node_id"])
                self._node_docs[nid].add(did)
                self._doc_nodes_map[did].add(nid)

            for row in conn.execute("SELECT * FROM edges"):
                u = str(row["source_id"])
                v = str(row["target_id"])
                rel = str(row["relation"])
                w = float(row["weight"])
                dids = list(json.loads(str(row["doc_ids_json"])))
                self._adj_all[u].append((v, w, dids))
                self._adj_all[v].append((u, w, dids))
                if rel == "CO_OCCURS":
                    self._adj_concrete[u].append((v, w, dids))
                    self._adj_concrete[v].append((u, w, dids))

        if not corpus_texts:
            self._doc_dense_matrix = None
            return

        ng_min = int(self.weights["tfidf_ngram_min"])
        ng_max = int(self.weights["tfidf_ngram_max"])
        max_feat = int(self.cell["tfidf_max_features"])
        min_df = int(self.weights["tfidf_min_df"])
        self._vectorizer = TfidfVectorizer(
            max_features=max_feat,
            ngram_range=(ng_min, ng_max),
            sublinear_tf=True,
            min_df=min_df,
            stop_words="english",
        )
        tfidf_mat = self._vectorizer.fit_transform(corpus_texts)
        n_docs, n_feat = tfidf_mat.shape
        eps = float(self.scale["epsilon"])

        svd_target = int(self.cell["svd_dims"])
        max_rank = min(svd_target, max(1, n_docs - 1), max(1, n_feat - 1))
        if n_docs > 1 and n_feat > 1 and max_rank >= 1:
            self._svd = TruncatedSVD(
                n_components=max_rank,
                random_state=int(self.weights["svd_random_state"]),
            )
            svd_mat = self._svd.fit_transform(tfidf_mat)
        else:
            self._svd = None
            svd_mat = tfidf_mat.toarray()

        svd_norms = np.linalg.norm(svd_mat, axis=1, keepdims=True)
        svd_unit = svd_mat / np.maximum(svd_norms, eps)

        concept_raw = np.vstack([self._concept_vector_for_text(t) for t in corpus_texts])
        df_counts = np.sum(concept_raw > 0.0, axis=0)
        self._concept_idf = np.log((float(n_docs) + 1.0) / (df_counts + 1.0)) + 1.0
        concept_weighted = concept_raw * self._concept_idf
        c_norms = np.linalg.norm(concept_weighted, axis=1, keepdims=True)
        concept_unit = concept_weighted / np.maximum(c_norms, eps)

        svd_w = math.sqrt(float(self.weights["svd_vector_blend"]))
        con_w = math.sqrt(float(self.weights["concept_vector_blend"]))
        combined = np.hstack([svd_w * svd_unit, con_w * concept_unit])
        comb_norms = np.linalg.norm(combined, axis=1, keepdims=True)
        self._doc_dense_matrix = combined / np.maximum(comb_norms, eps)

    def _encode_query_vector(self, redacted_query: str) -> np.ndarray | None:
        if self._vectorizer is None or self._doc_dense_matrix is None or self._concept_idf is None:
            return None
        eps = float(self.scale["epsilon"])
        q_tfidf = self._vectorizer.transform([redacted_query])
        if self._svd is not None:
            q_svd = self._svd.transform(q_tfidf)[0]
        else:
            q_svd = q_tfidf.toarray()[0]
        q_svd_norm = float(np.linalg.norm(q_svd))
        q_svd_unit = q_svd / max(q_svd_norm, eps)

        q_con_raw = self._concept_vector_for_text(redacted_query) * self._concept_idf
        q_con_norm = float(np.linalg.norm(q_con_raw))
        q_con_unit = q_con_raw / max(q_con_norm, eps)

        svd_w = math.sqrt(float(self.weights["svd_vector_blend"]))
        con_w = math.sqrt(float(self.weights["concept_vector_blend"]))
        q_comb = np.concatenate([svd_w * q_svd_unit, con_w * q_con_unit])
        q_comb_norm = float(np.linalg.norm(q_comb))
        if q_comb_norm <= eps:
            return np.zeros_like(q_comb)
        return q_comb / q_comb_norm

    def _bm25_candidates(self, redacted_query: str, limit: int) -> list[tuple[str, float]]:
        tokens = [
            tok.lower()
            for tok in FTS_WORD_RE.findall(redacted_query)
            if len(tok) >= int(self.graph_cfg["min_entity_len"])
        ]
        if not tokens:
            return []
        unique_toks = list(dict.fromkeys(tokens))
        fts_expr = " OR ".join(f'"{t}"' for t in unique_toks)
        scores_by_doc: dict[str, float] = {}
        with self._connect() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT doc_id, bm25(chunks_fts) AS rank_score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        for row in rows:
            did = str(row["doc_id"])
            # SQLite FTS5 bm25() returns more negative numbers for better matches.
            pos_score = max(0.0, -float(row["rank_score"]))
            if did not in scores_by_doc or pos_score > scores_by_doc[did]:
                scores_by_doc[did] = pos_score
        return sorted(scores_by_doc.items(), key=lambda kv: (-kv[1], kv[0]))

    def _vector_candidates(self, redacted_query: str, limit: int) -> list[tuple[str, float]]:
        q_vec = self._encode_query_vector(redacted_query)
        if q_vec is None or self._doc_dense_matrix is None:
            return []
        sims = self._doc_dense_matrix @ q_vec
        ranked_idx = np.argsort(-sims)[:limit]
        out: list[tuple[str, float]] = []
        for idx in ranked_idx:
            val = float(sims[int(idx)])
            if val > 0.0:
                out.append((self._doc_ids[int(idx)], val))
        return out

    def shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int | None = None,
        entity_only: bool = True,
    ) -> dict[str, Any]:
        """Compute exact BFS shortest path between two graph nodes with document provenance."""
        hop_cap = max_hops if max_hops is not None else int(self.cell["graph_max_hops"])
        src = self._resolve_node_identifier(source_id)
        dst = self._resolve_node_identifier(target_id)
        if src is None or dst is None:
            return {
                "found": False,
                "source": source_id,
                "target": target_id,
                "hops": -1,
                "path_nodes": [],
                "supporting_doc_ids": [],
                "edges": [],
            }
        if src == dst:
            return {
                "found": True,
                "source": src,
                "target": dst,
                "hops": 0,
                "path_nodes": [src],
                "supporting_doc_ids": sorted(self._node_docs.get(src, set())),
                "edges": [],
            }
        adj = self._adj_concrete if entity_only else self._adj_all
        queue: deque[tuple[str, list[str], list[dict[str, Any]]]] = deque([(src, [src], [])])
        visited: set[str] = {src}
        while queue:
            cur, path_nodes, path_edges = queue.popleft()
            if len(path_edges) >= hop_cap:
                continue
            for nxt, weight, doc_ids in sorted(adj.get(cur, []), key=lambda item: (-item[1], item[0])):
                edge_rec = {
                    "source": cur,
                    "target": nxt,
                    "weight": weight,
                    "doc_ids": doc_ids,
                }
                if nxt == dst:
                    final_edges = path_edges + [edge_rec]
                    supp: set[str] = set()
                    for e in final_edges:
                        supp.update(e["doc_ids"])
                    return {
                        "found": True,
                        "source": src,
                        "target": dst,
                        "hops": len(final_edges),
                        "path_nodes": path_nodes + [nxt],
                        "supporting_doc_ids": sorted(supp),
                        "edges": final_edges,
                    }
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path_nodes + [nxt], path_edges + [edge_rec]))
        return {
            "found": False,
            "source": src,
            "target": dst,
            "hops": -1,
            "path_nodes": [],
            "supporting_doc_ids": [],
            "edges": [],
        }

    def _resolve_node_identifier(self, raw_identifier: str) -> str | None:
        if raw_identifier in self._node_info:
            return raw_identifier
        low = raw_identifier.strip().lower()
        if low in self._label_to_node_id:
            return self._label_to_node_id[low]
        # Try running raw identifier through the archive PII firewall to resolve blind-index actors/IDs.
        red = self.firewall.redact_text(raw_identifier).redacted_text.strip()
        if red.lower() in self._label_to_node_id:
            return self._label_to_node_id[red.lower()]
        for ntype in CONCRETE_NODE_TYPES:
            cand = self._normalize_node_id(ntype, red)
            if cand in self._node_info:
                return cand
        return None

    def _make_snippet(self, doc_id: str, redacted_query: str) -> str:
        body = str(self._doc_meta[doc_id]["body"])
        max_chars = int(self.scale["snippet_max_chars"])
        if len(body) <= max_chars:
            return body
        q_terms = [t.lower() for t in FTS_WORD_RE.findall(redacted_query) if len(t) >= int(self.graph_cfg["min_entity_len"])]
        body_low = body.lower()
        best_pos = 0
        for term in q_terms:
            idx = body_low.find(term)
            if idx != -1:
                best_pos = max(0, idx - int(self.scale["thirty"]))
                break
        return body[best_pos : best_pos + max_chars].strip()

    def search(
        self,
        query: str,
        mode: str = "hybrid_graph_vector",
        top_k: int | None = None,
    ) -> SearchResponse:
        """Execute bm25_only, vector_only, or hybrid_graph_vector retrieval with latency tracking."""
        t0 = time.monotonic()
        if not self._doc_ids:
            self.load_memory_indexes()
        k = top_k if top_k is not None else int(self.cell["top_k"])
        pool = k * int(self.weights["candidate_pool_multiplier"])
        redacted_q = self.firewall.redact_text(query).redacted_text

        bm25_list = self._bm25_candidates(redacted_q, limit=pool)
        vec_list = self._vector_candidates(redacted_q, limit=pool)
        bm25_ranks = {did: idx + 1 for idx, (did, _) in enumerate(bm25_list)}
        vec_ranks = {did: idx + 1 for idx, (did, _) in enumerate(vec_list)}

        # Identify concrete query entities and check graph existence.
        raw_q_entities = self.extract_entities(redacted_q)
        resolved_ents: list[str] = []
        unresolved_ents: list[str] = []
        for nid, _ntype, _label in raw_q_entities:
            if nid in self._node_info:
                resolved_ents.append(nid)
            else:
                unresolved_ents.append(nid)

        if mode == "bm25_only":
            top_raw = bm25_list[0][1] if bm25_list else 0.0
            abstained = (not bm25_list) or (top_raw < float(self.weights["abstention_bm25_min_raw"]))
            reason = "below_bm25_threshold" if abstained else "sufficient_bm25_evidence"
            hits = [] if abstained else [
                SearchHit(
                    doc_id=did,
                    title=str(self._doc_meta[did]["title"]),
                    collection=str(self._doc_meta[did]["collection"]),
                    score=round(sc, int(self.scale["decimal_places_rate"])),
                    snippet=self._make_snippet(did, redacted_q),
                    bm25_rank=bm25_ranks.get(did),
                    vector_rank=vec_ranks.get(did),
                )
                for did, sc in bm25_list[:k]
            ]
            ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
            return SearchResponse(
                query=query,
                redacted_query=redacted_q,
                mode=mode,
                hits=hits,
                abstained=abstained,
                abstention_reason=reason,
                latency_ms=round(ms, int(self.scale["decimal_places_ms"])),
                resolved_query_entities=resolved_ents,
                unresolved_query_entities=unresolved_ents,
            )

        if mode == "vector_only":
            top_cos = vec_list[0][1] if vec_list else 0.0
            abstained = (not vec_list) or (top_cos < float(self.weights["abstention_vector_min_cosine"]))
            reason = "below_vector_threshold" if abstained else "sufficient_vector_evidence"
            hits = [] if abstained else [
                SearchHit(
                    doc_id=did,
                    title=str(self._doc_meta[did]["title"]),
                    collection=str(self._doc_meta[did]["collection"]),
                    score=round(sc, int(self.scale["decimal_places_rate"])),
                    snippet=self._make_snippet(did, redacted_q),
                    bm25_rank=bm25_ranks.get(did),
                    vector_rank=vec_ranks.get(did),
                )
                for did, sc in vec_list[:k]
            ]
            ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
            return SearchResponse(
                query=query,
                redacted_query=redacted_q,
                mode=mode,
                hits=hits,
                abstained=abstained,
                abstention_reason=reason,
                latency_ms=round(ms, int(self.scale["decimal_places_ms"])),
                resolved_query_entities=resolved_ents,
                unresolved_query_entities=unresolved_ents,
            )

        # --- hybrid_graph_vector ("Org Brain") ---
        # Gate 1: Missing explicit concrete entity gate.
        total_q_ents = len(resolved_ents) + len(unresolved_ents)
        if total_q_ents > 0:
            cov = float(len(resolved_ents)) / float(total_q_ents)
            if cov < float(self.weights["abstention_entity_coverage_min"]):
                ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
                return SearchResponse(
                    query=query,
                    redacted_query=redacted_q,
                    mode=mode,
                    hits=[],
                    abstained=True,
                    abstention_reason="unresolved_query_entities",
                    latency_ms=round(ms, int(self.scale["decimal_places_ms"])),
                    resolved_query_entities=resolved_ents,
                    unresolved_query_entities=unresolved_ents,
                )

        # Gate 2: Multi-entity connection reachability & shortest-path bridge discovery.
        q_low = redacted_q.lower()
        is_connection_query = any(cue in q_low for cue in LINK_QUERY_CUES)
        shortest_paths: list[dict[str, Any]] = []
        bridge_doc_boost: Counter[str] = Counter()
        if len(resolved_ents) >= int(self.scale["two"]):
            any_path_found = False
            for i in range(len(resolved_ents)):
                for j in range(i + 1, len(resolved_ents)):
                    sp = self.shortest_path(resolved_ents[i], resolved_ents[j], entity_only=True)
                    shortest_paths.append(sp)
                    if sp["found"]:
                        any_path_found = True
                        endpoint_docs = self._node_docs.get(resolved_ents[i], set()) | self._node_docs.get(resolved_ents[j], set())
                        for edge in sp["edges"]:
                            for did in edge["doc_ids"]:
                                # Give extra elevation to hidden bridge documents not directly attached to endpoints.
                                mult = float(self.scale["two"]) if did not in endpoint_docs else 1.0
                                bridge_doc_boost[did] += mult
            if is_connection_query and not any_path_found and bool(self.weights["abstention_disconnected_requires_path"]):
                ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
                return SearchResponse(
                    query=query,
                    redacted_query=redacted_q,
                    mode=mode,
                    hits=[],
                    abstained=True,
                    abstention_reason="no_graph_path_between_entities",
                    latency_ms=round(ms, int(self.scale["decimal_places_ms"])),
                    resolved_query_entities=resolved_ents,
                    unresolved_query_entities=unresolved_ents,
                    shortest_paths=shortest_paths,
                )

        # Fuse BM25 + dense vector via Reciprocal Rank Fusion (RRF).
        rrf_k = float(self.cell["rrf_k"])
        w_bm25 = float(self.weights["bm25_weight"])
        w_vec = float(self.weights["vector_weight"])
        w_neighbor = float(self.weights["graph_neighbor_weight"])
        w_bridge = float(self.weights["graph_bridge_weight"])
        decay = float(self.weights["neighbor_decay_factor"])

        fused: dict[str, float] = defaultdict(float)
        graph_contrib: dict[str, float] = defaultdict(float)
        for did, r in bm25_ranks.items():
            fused[did] += w_bm25 / (rrf_k + float(r))
        for did, r in vec_ranks.items():
            fused[did] += w_vec / (rrf_k + float(r))

        # 2-hop entity neighborhood expansion from resolved query entities + top seed docs.
        seed_entities: set[str] = set(resolved_ents)
        if not seed_entities:
            seed_n = int(self.weights["seed_doc_count"])
            top_seeds = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:seed_n]
            for sdid, _ in top_seeds:
                for nid in self._doc_nodes_map.get(sdid, set()):
                    if self._node_info[nid]["node_type"] in CONCRETE_NODE_TYPES:
                        seed_entities.add(nid)

        neighbor_doc_scores: dict[str, float] = defaultdict(float)
        hop_limit = min(int(self.cell["graph_max_hops"]), int(self.scale["two"]))
        min_edge_w = float(self.weights["min_edge_weight_for_traversal"])
        for seed in seed_entities:
            frontier: list[tuple[str, int, float]] = [(seed, 0, 1.0)]
            seen_local: set[str] = {seed}
            while frontier:
                cur, depth, strength = frontier.pop(0)
                if depth >= hop_limit:
                    continue
                for nxt, ew, edocs in self._adj_concrete.get(cur, []):
                    if ew < min_edge_w:
                        continue
                    nxt_strength = strength * decay * min(1.0, ew)
                    for did in edocs:
                        neighbor_doc_scores[did] += nxt_strength
                    if nxt not in seen_local:
                        seen_local.add(nxt)
                        frontier.append((nxt, depth + 1, nxt_strength))

        neighbor_ranked = sorted(neighbor_doc_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        for rank_idx, (did, _) in enumerate(neighbor_ranked[:pool]):
            inc = w_neighbor / (rrf_k + float(rank_idx + 1))
            fused[did] += inc
            graph_contrib[did] += inc

        bridge_ranked = sorted(bridge_doc_boost.items(), key=lambda kv: (-kv[1], kv[0]))
        for rank_idx, (did, boost_val) in enumerate(bridge_ranked):
            inc = (w_bridge * boost_val) / (rrf_k + float(rank_idx + 1))
            fused[did] += inc
            graph_contrib[did] += inc

        ranked_all = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        top_score = ranked_all[0][1] if ranked_all else 0.0
        abstained = (not ranked_all) or (top_score < float(self.weights["abstention_hybrid_min_score"]))
        reason = "below_hybrid_threshold" if abstained else "sufficient_hybrid_graph_evidence"

        hits: list[SearchHit] = []
        if not abstained:
            for did, sc in ranked_all[:k]:
                matched = sorted(
                    self._node_info[nid]["label"]
                    for nid in (self._doc_nodes_map.get(did, set()) & set(resolved_ents))
                    if nid in self._node_info
                )
                hits.append(
                    SearchHit(
                        doc_id=did,
                        title=str(self._doc_meta[did]["title"]),
                        collection=str(self._doc_meta[did]["collection"]),
                        score=round(sc, int(self.scale["decimal_places_rate"])),
                        snippet=self._make_snippet(did, redacted_q),
                        bm25_rank=bm25_ranks.get(did),
                        vector_rank=vec_ranks.get(did),
                        graph_boost=round(graph_contrib.get(did, 0.0), int(self.scale["decimal_places_rate"])),
                        matched_entities=matched,
                    )
                )

        ms = (time.monotonic() - t0) * float(self.scale["ms_per_sec"])
        return SearchResponse(
            query=query,
            redacted_query=redacted_q,
            mode=mode,
            hits=hits,
            abstained=abstained,
            abstention_reason=reason,
            latency_ms=round(ms, int(self.scale["decimal_places_ms"])),
            resolved_query_entities=resolved_ents,
            unresolved_query_entities=unresolved_ents,
            shortest_paths=shortest_paths,
        )

    def connected_components(self, entity_only: bool = True) -> list[list[str]]:
        """Return connected components of the knowledge graph sorted largest-first."""
        if not self._node_info:
            self.load_memory_indexes()
        adj = self._adj_concrete if entity_only else self._adj_all
        nodes = [
            nid
            for nid, info in self._node_info.items()
            if (not entity_only) or (info["node_type"] in CONCRETE_NODE_TYPES)
        ]
        visited: set[str] = set()
        comps: list[list[str]] = []
        for nid in sorted(nodes):
            if nid in visited:
                continue
            comp: list[str] = []
            queue: deque[str] = deque([nid])
            visited.add(nid)
            while queue:
                cur = queue.popleft()
                comp.append(cur)
                for nxt, _, _ in adj.get(cur, []):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            comps.append(sorted(comp))
        comps.sort(key=lambda c: (-len(c), c[0]))
        return comps

    def compute_graph_analytics(self, entity_only: bool = True) -> dict[str, Any]:
        """Compute degree, connected components, and exact Brandes betweenness centrality."""
        if not self._node_info:
            self.load_memory_indexes()
        adj = self._adj_concrete if entity_only else self._adj_all
        nodes = sorted(
            nid
            for nid, info in self._node_info.items()
            if (not entity_only) or (info["node_type"] in CONCRETE_NODE_TYPES)
        )
        degree = {nid: len(adj.get(nid, [])) for nid in nodes}
        comps = self.connected_components(entity_only=entity_only)

        # Brandes exact unweighted betweenness centrality bounded by betweenness_max_nodes.
        max_n = int(self.graph_cfg["betweenness_max_nodes"])
        subset = sorted(nodes, key=lambda n: (-degree[n], n))[:max_n]
        subset_set = set(subset)
        bc: dict[str, float] = {n: 0.0 for n in subset}
        for s in subset:
            stack: list[str] = []
            pred: dict[str, list[str]] = {w: [] for w in subset}
            sigma: dict[str, float] = {w: 0.0 for w in subset}
            sigma[s] = 1.0
            dist: dict[str, int] = {w: -1 for w in subset}
            dist[s] = 0
            q: deque[str] = deque([s])
            while q:
                v = q.popleft()
                stack.append(v)
                for w, _, _ in adj.get(v, []):
                    if w not in subset_set:
                        continue
                    if dist[w] < 0:
                        q.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta: dict[str, float] = {w: 0.0 for w in subset}
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    if sigma[w] > 0.0:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != s:
                    bc[w] += delta[w]

        half = float(self.scale["half"])
        denom = max(1.0, float(len(subset) - 1) * float(max(1, len(subset) - int(self.scale["two"]))))
        for n in bc:
            bc[n] = round((bc[n] * half) / denom, int(self.scale["decimal_places_rate"]))

        top_n = int(self.graph_cfg["bridge_top_n"])
        bridges = sorted(
            [
                {
                    "node_id": n,
                    "node_type": self._node_info[n]["node_type"],
                    "label": self._node_info[n]["label"],
                    "degree": degree[n],
                    "betweenness": bc[n],
                    "doc_count": int(self._node_info[n]["doc_count"]),
                }
                for n in subset
            ],
            key=lambda item: (-item["betweenness"], -item["degree"], item["node_id"]),
        )[:top_n]

        type_counts = Counter(info["node_type"] for info in self._node_info.values())
        return {
            "total_nodes": len(self._node_info),
            "concrete_entity_nodes": len(nodes),
            "node_type_counts": dict(sorted(type_counts.items())),
            "connected_component_count": len(comps),
            "largest_component_size": len(comps[0]) if comps else 0,
            "top_bridge_nodes": bridges,
        }

    def export_org_brain_payload(self, out_path: Path | None = None) -> dict[str, Any]:
        """Export privacy-safe candidate edges aligned with org-life-brain MCP brain_propose_edges."""
        if not self._node_info:
            self.load_memory_indexes()
        max_edges = int(self.graph_cfg["max_org_brain_export_edges"])
        conf_scale = float(self.graph_cfg["default_confidence_scale"])
        candidate_edges: list[dict[str, Any]] = []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_id, target_id, relation, weight, doc_ids_json
                FROM edges
                ORDER BY weight DESC, source_id ASC, target_id ASC
                LIMIT ?
                """,
                (max_edges,),
            ).fetchall()

        for row in rows:
            src = str(row["source_id"])
            dst = str(row["target_id"])
            dids = list(json.loads(str(row["doc_ids_json"])))
            doc_hashes = [
                str(self._doc_meta[d]["redacted_sha256"])[: int(self.scale["hash_prefix_len"])]
                for d in dids
                if d in self._doc_meta
            ]
            w = float(row["weight"])
            conf = int(min(conf_scale, round((1.0 - math.exp(-w)) * conf_scale)))
            candidate_edges.append(
                {
                    "source_id": src,
                    "source_type": self._node_info[src]["node_type"],
                    "source_label": self._node_info[src]["label"],
                    "target_id": dst,
                    "target_type": self._node_info[dst]["node_type"],
                    "target_label": self._node_info[dst]["label"],
                    "relation": str(row["relation"]),
                    "weight": round(w, int(self.scale["decimal_places_rate"])),
                    "confidence_0_100": conf,
                    "evidence_doc_count": len(dids),
                    "evidence_doc_hashes": doc_hashes,
                }
            )

        payload = {
            "schema_id": "org-life-brain.propose-edges-candidate.v1",
            "mcp_server": "org-life-brain",
            "mcp_tool": "brain_propose_edges",
            "mcp_call_params": {"refresh": True},
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate_edge_count": len(candidate_edges),
            "candidate_edges": candidate_edges,
        }
        serialized = json.dumps(payload, indent=int(self.scale["json_indent"]), sort_keys=True)
        audit = self.firewall.verify_zero_leaks(serialized)
        payload["pii_leak_audit"] = {
            "passed": audit.passed,
            "leak_count": audit.leak_count,
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=int(self.scale["json_indent"]), sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return payload

    def fetch_all_documents(self) -> list[dict[str, Any]]:
        """Return all PII-firewalled documents stored in SQLite."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM documents ORDER BY doc_id")]

    def fetch_graph_snapshot(self, max_nodes: int | None = None, max_edges: int | None = None) -> dict[str, Any]:
        """Return a bounded graph snapshot suitable for interactive offline SVG portals."""
        if not self._node_info:
            self.load_memory_indexes()
        n_lim = max_nodes if max_nodes is not None else int(self.graph_cfg["max_nodes_in_portal"])
        e_lim = max_edges if max_edges is not None else int(self.graph_cfg["max_edges_in_portal"])
        ranked_nodes = sorted(
            self._node_info.values(),
            key=lambda x: (0 if x["node_type"] in CONCRETE_NODE_TYPES else 1, -int(x["doc_count"]), -int(x["mention_count"]), str(x["node_id"])),
        )[:n_lim]
        keep_ids = {str(n["node_id"]) for n in ranked_nodes}
        edges_out: list[dict[str, Any]] = []
        with self._connect() as conn:
            for row in conn.execute("SELECT source_id, target_id, relation, weight, doc_ids_json FROM edges ORDER BY weight DESC"):
                u, v = str(row["source_id"]), str(row["target_id"])
                if u in keep_ids and v in keep_ids:
                    edges_out.append(
                        {
                            "source": u,
                            "target": v,
                            "relation": str(row["relation"]),
                            "weight": float(row["weight"]),
                            "doc_ids": list(json.loads(str(row["doc_ids_json"]))),
                        }
                    )
                    if len(edges_out) >= e_lim:
                        break
        return {
            "nodes": ranked_nodes,
            "edges": edges_out,
        }
