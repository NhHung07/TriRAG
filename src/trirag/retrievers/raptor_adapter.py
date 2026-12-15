"""Adapter cho RAPTOR (ICLR 2024) — kế thừa mã nguồn ``third_party/raptor``.

* Dùng chung ``Embedder`` và ``CachedLLM`` của dự án để so sánh công bằng với các phương pháp khác.
* Nút lá (tầng 0) = các tài liệu/chunk đầu vào → giữ nguyên ``source_doc_id`` nguồn.
* Nút tóm tắt (tầng >= 1) = tóm tắt của một cụm nút tầng dưới → ``source_doc_ids`` là hợp
  đệ quy các ``doc_id`` của toàn bộ nút lá con cháu, được xếp hạng ưu tiên theo độ tương đồng
  của từng nút lá với câu hỏi truy vấn.
* Hỗ trợ cả 2 chế độ truy hồi trong bài báo: ``collapsed`` (``collapsed_tree`` — mặc định, tốt
  nhất trong paper) và ``traversal`` (``tree_traversal``), cùng cơ chế ``share_index_from`` để
  hai chế độ dùng chung một cây RAPTOR mà không tốn thêm lượt gọi LLM tóm tắt.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.chunking import split_document
from ..data.schema import Document
from ..embeddings import _normalize
from ..utils import PROJECT_ROOT, load_env, read_json, truncate_tokens, write_json
from .base import RetrievalResult, RetrievedItem, Retriever

log = logging.getLogger(__name__)

RAPTOR_DIR = PROJECT_ROOT / "third_party" / "raptor"
_CL100K_CACHE_KEY = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"


class _FallbackTokenizer:
    """Tokenizer dự phòng khi chạy offline chưa có file BPE ``cl100k_base`` trong cache."""

    _TOKEN_RE = re.compile(r"\S+\s*|\n+")

    def encode(self, text: str, **_kwargs) -> list[int]:
        """Tách token thô và ánh xạ mỗi mảnh tối đa 4 ký tự thành một id số nguyên."""
        if not text:
            return []
        ids: list[int] = []
        for tok in self._TOKEN_RE.findall(text):
            n_sub = max(1, (len(tok) + 3) // 4)
            for j in range(n_sub):
                chunk = tok[j * 4 : (j + 1) * 4]
                ids.append(sum((i + 1) * ord(ch) for i, ch in enumerate(chunk)))
        return ids

    def decode(self, tokens: list[int], **_kwargs) -> str:
        """Tạo chuỗi giả lập phục vụ kiểm tra kích thước token (không dùng để sinh văn bản)."""
        return " ".join(f"tok{t}" for t in tokens)


def _find_cl100k_cache_dir() -> Path | None:
    """Tìm thư mục đã chứa file BPE ``cl100k_base`` trên đĩa để tránh treo tải mạng khi offline."""
    candidates = [
        os.environ.get("TIKTOKEN_CACHE_DIR"),
        os.environ.get("DATA_GYM_CACHE_DIR"),
        str(PROJECT_ROOT / ".cache" / "tiktoken"),
        str(Path(tempfile.gettempdir()) / "data-gym-cache"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if (p / _CL100K_CACHE_KEY).is_file():
            return p
    return None


def _import_raptor():
    """Nạp các thành phần xây dựng cây từ submodule ``third_party/raptor`` một cách gọn nhẹ."""
    import types

    if not (RAPTOR_DIR / "raptor").is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy submodule RAPTOR tại {RAPTOR_DIR}. "
            "Chạy `git submodule update --init third_party/raptor` trước khi dùng RAPTOR."
        )

    load_env()
    if str(RAPTOR_DIR) not in sys.path:
        sys.path.insert(0, str(RAPTOR_DIR))

    # Tạo gói nhẹ `raptor` trỏ thẳng tới thư mục con để KHÔNG nạp `raptor/__init__.py`
    # (tránh kéo theo `QAModels` -> T5ForConditionalGeneration, FaissRetriever không dùng tới).
    if "raptor" not in sys.modules:
        pkg = types.ModuleType("raptor")
        pkg.__path__ = [str(RAPTOR_DIR / "raptor")]  # type: ignore[attr-defined]
        sys.modules["raptor"] = pkg

    # `EmbeddingModels.py` import `SentenceTransformer` ở đầu file dù ta truyền `_EmbedModel` riêng;
    # tạo stub mỏng nếu môi trường chỉ cài gói cơ sở (VD chạy smoke test với HashEmbedder).
    if "sentence_transformers" not in sys.modules:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            st_stub = types.ModuleType("sentence_transformers")
            st_stub.SentenceTransformer = object  # type: ignore[attr-defined]
            sys.modules["sentence_transformers"] = st_stub

    import tiktoken

    cache_dir = _find_cl100k_cache_dir()
    if cache_dir is not None:
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache_dir))
        try:
            tiktoken.get_encoding("cl100k_base")
        except Exception:
            tiktoken.get_encoding = lambda *_a, **_kw: _FallbackTokenizer()  # type: ignore[assignment]
    else:
        # Không chặn tiến trình chờ tải mạng từ blob storage khi chưa có cache cục bộ
        tiktoken.get_encoding = lambda *_a, **_kw: _FallbackTokenizer()  # type: ignore[assignment]

    from raptor.cluster_tree_builder import ClusterTreeBuilder, ClusterTreeConfig
    from raptor.cluster_utils import RAPTOR_Clustering
    from raptor.EmbeddingModels import BaseEmbeddingModel
    from raptor.SummarizationModels import BaseSummarizationModel
    from raptor.tree_structures import Node, Tree

    return (
        BaseEmbeddingModel,
        BaseSummarizationModel,
        ClusterTreeBuilder,
        ClusterTreeConfig,
        RAPTOR_Clustering,
        Node,
        Tree,
    )


def _leaf_doc_ids(
    node_idx: int, all_nodes: dict, leaf_sources: dict[int, str], memo: dict[int, list[str]]
) -> list[str]:
    """Thu thập đệ quy (có memoize) toàn bộ ``source_doc_id`` của các nút lá thuộc cây con ``node_idx``."""
    if node_idx in memo:
        return memo[node_idx]
    if node_idx in leaf_sources:
        memo[node_idx] = [leaf_sources[node_idx]]
        return memo[node_idx]
    node = all_nodes.get(node_idx)
    children = getattr(node, "children", None) or []
    seen: dict[str, None] = {}
    for ch in children:
        for did in _leaf_doc_ids(int(ch), all_nodes, leaf_sources, memo):
            seen.setdefault(did, None)
    memo[node_idx] = list(seen)
    return memo[node_idx]


def _normalize_mode(raw_mode: str | None) -> str:
    """Chuẩn hoá tên chế độ truy hồi RAPTOR về ``collapsed``, ``traversal`` hoặc ``hybrid_collapsed``."""
    mode = str(raw_mode or "collapsed").strip().lower()
    if mode in ("collapsed", "collapsed_tree"):
        return "collapsed"
    if mode in ("traversal", "tree_traversal"):
        return "traversal"
    if mode in ("hybrid_collapsed", "raptor_hybrid", "hybrid"):
        return "hybrid_collapsed"
    raise ValueError(
        f"Chế độ RAPTOR không hỗ trợ: '{raw_mode}'. Dùng 'collapsed', 'traversal', hoặc 'hybrid_collapsed'."
    )


def _safe_split_nodes(nodes: list, step_hint: int | None = None) -> list[list]:
    """Chia nhóm nút đều theo lát cắt cố định làm phương án dự phòng khi UMAP/GMM không tách được cụm."""
    n = len(nodes)
    if n <= 2:
        return [list(nodes)]
    step = step_hint or (max(2, (n + 1) // 2) if n <= 6 else max(2, n // 3))
    return [list(nodes[i : i + step]) for i in range(0, n, step)]


class RaptorRetriever(Retriever):
    """Adapter cho RAPTOR (ICLR 2024) hỗ trợ cây tóm tắt phân cấp và 3 chế độ truy hồi."""

    type_name = "raptor"

    def _build(self, docs: list[Document], index_dir: Path):
        """Cắt nút lá, gom cụm UMAP/GMM, tóm tắt phân tầng bằng LLM và lưu ``raptor_tree.pkl``."""
        _normalize_mode(self.params.get("mode", "collapsed"))
        shared = self._shared_dir("raptor_tree.pkl")
        if shared is not None:
            log.info("[%s] dùng chung cây RAPTOR từ %s", self.name, shared)
            try:
                rel = str(shared.resolve().relative_to(PROJECT_ROOT.resolve()))
            except ValueError:
                rel = ""
            write_json(index_dir / "shared_from.json", {"rel_path": rel, "path": str(shared)})
            self._load_from(shared)
            return {
                "shared_from": rel or str(shared),
                **self.tree_stats(),
            }

        (
            BaseEmbeddingModel,
            BaseSummarizationModel,
            ClusterTreeBuilder,
            ClusterTreeConfig,
            RAPTOR_Clustering,
            Node,
            Tree,
        ) = _import_raptor()

        max_leaf_tokens = int(self.params.get("leaf_tokens", 200))
        leaf_docs: list[Document] = []
        for d in docs:
            leaf_docs.extend(split_document(d, max_leaf_tokens))

        embedder = self.c.embedder
        llm = self.c.index_llm
        tag = self.llm_tag
        max_ctx_tokens = int(self.params.get("summary_input_tokens", 3000))

        class _EmbedModel(BaseEmbeddingModel):
            """Cầu nối embedding của RAPTOR về ``Embedder`` dùng chung (chạy trên nút tóm tắt mới sinh)."""

            def create_embedding(self, text: str):
                """Sinh vector biểu diễn cho văn bản tóm tắt của một nút cha."""
                return embedder.encode([text])[0].tolist()

        class _SumModel(BaseSummarizationModel):
            """Cầu nối tóm tắt cụm văn bản của RAPTOR qua ``CachedLLM``."""

            def summarize(self, context: str, max_tokens: int = 150):
                """Tóm tắt cụm nút tầng dưới, giữ lại thực thể, con số, ngày tháng và quan hệ."""
                ctx = truncate_tokens(context, max_ctx_tokens)
                prompt = (
                    "Write a concise summary of the following passages, preserving key entities, "
                    f"numbers, dates, and factual relations:\n\n{ctx}\n\nSummary:"
                )
                return llm.generate(prompt, max_tokens=max_tokens, temperature=0.0, tag=tag)

        class _SafeClustering(RAPTOR_Clustering):
            """Bọc thuật toán UMAP/GMM gốc của RAPTOR với cơ chế chặn đệ quy vô tận và fallback an toàn."""

            @staticmethod
            def perform_clustering(
                nodes,
                embedding_model_name,
                max_length_in_cluster=3500,
                tokenizer=None,
                reduction_dimension=10,
                threshold=0.1,
                verbose=False,
                _depth=0,
            ):
                """Phân cụm ``nodes`` theo embedding; tự chia đều nếu cụm vượt ngữ cảnh hoặc quá ít nút."""
                n = len(nodes)
                if n <= 2:
                    return [list(nodes)]
                # Chặn đệ quy vô hạn khi GMM gom toàn bộ vào 1 cụm vượt quá max_length_in_cluster
                # hoặc khi số nút nhỏ hơn ngưỡng chiều của UMAP (n_components < n - 2)
                if _depth >= 3 or n <= max(6, reduction_dimension + 3):
                    return _safe_split_nodes(list(nodes))
                try:
                    from raptor.cluster_utils import perform_clustering as _raw_gmm_umap

                    tok = tokenizer or _FallbackTokenizer()
                    embeddings = np.asarray([node.embeddings[embedding_model_name] for node in nodes])
                    eff_cluster_dim = max(1, min(reduction_dimension, n - 3))
                    raw_clusters = _raw_gmm_umap(
                        embeddings, dim=eff_cluster_dim, threshold=threshold, verbose=verbose
                    )
                    labels = np.unique(np.concatenate(raw_clusters)) if any(len(c) for c in raw_clusters) else []
                    if len(labels) == 0:
                        return _safe_split_nodes(list(nodes))
                    node_clusters = []
                    for label in labels:
                        cluster_nodes = [nodes[i] for i, c in enumerate(raw_clusters) if label in c]
                        if len(cluster_nodes) <= 1:
                            if cluster_nodes:
                                node_clusters.append(cluster_nodes)
                            continue
                        total_len = sum(len(tok.encode(nd.text)) for nd in cluster_nodes)
                        if total_len > max_length_in_cluster and len(cluster_nodes) < n:
                            node_clusters.extend(
                                _SafeClustering.perform_clustering(
                                    cluster_nodes,
                                    embedding_model_name,
                                    max_length_in_cluster=max_length_in_cluster,
                                    tokenizer=tok,
                                    reduction_dimension=min(reduction_dimension, max(2, len(cluster_nodes) - 3)),
                                    threshold=threshold,
                                    verbose=verbose,
                                    _depth=_depth + 1,
                                )
                            )
                        elif total_len > max_length_in_cluster:
                            node_clusters.extend(_safe_split_nodes(cluster_nodes, max(2, len(cluster_nodes) // 2)))
                        else:
                            node_clusters.append(cluster_nodes)
                    return node_clusters or _safe_split_nodes(list(nodes))
                except Exception as e:
                    log.warning("RAPTOR UMAP/GMM fallback (%d nodes): %s", n, e)
                    return _safe_split_nodes(list(nodes))

        emb_key = "default"
        req_dim = int(self.params.get("reduction_dimension", 10))
        # Co chiều giảm cho kho vừa/nhỏ (VD 1 bài báo QASPER ngắn) để vẫn xây được tầng tóm tắt
        eff_dim = min(req_dim, max(2, len(leaf_docs) // 3)) if len(leaf_docs) >= 4 else req_dim
        thr = float(self.params.get("threshold", 0.1))

        cfg = ClusterTreeConfig(
            tokenizer=_FallbackTokenizer(),
            max_tokens=max_leaf_tokens,
            num_layers=int(self.params.get("num_layers", 3)),
            threshold=thr,
            top_k=int(self.params.get("top_k", 5)),
            selection_mode="top_k",
            summarization_length=int(self.params.get("summarization_length", 150)),
            summarization_model=_SumModel(),
            embedding_models={emb_key: _EmbedModel()},
            cluster_embedding_model=emb_key,
            reduction_dimension=eff_dim,
            clustering_algorithm=_SafeClustering,
            clustering_params={"threshold": thr},
        )
        builder = ClusterTreeBuilder(cfg)

        # Mã hoá toàn bộ nút lá theo lô để tận dụng GPU + cache
        leaf_vecs = embedder.encode([d.full_text for d in leaf_docs]) if leaf_docs else np.zeros((0, embedder.dim))
        leaf_nodes: dict[int, object] = {}
        self.leaf_sources: dict[int, str] = {}
        self.node_titles: dict[int, str] = {}
        for i, (d, v) in enumerate(zip(leaf_docs, leaf_vecs)):
            leaf_nodes[i] = Node(d.full_text, i, set(), {emb_key: v.tolist()})
            self.leaf_sources[i] = d.meta.get("source_doc_id", d.doc_id)
            self.node_titles[i] = d.title

        all_nodes = dict(leaf_nodes)
        layer_to_nodes = {0: list(leaf_nodes.values())}
        if leaf_nodes:
            root_nodes = builder.construct_tree(dict(leaf_nodes), all_nodes, layer_to_nodes, use_multithreading=False)
            num_layers = max(layer_to_nodes.keys())
        else:
            root_nodes = {}
            num_layers = 0
        self.tree = Tree(all_nodes, root_nodes, leaf_nodes, num_layers, layer_to_nodes)
        self._prepare_arrays(emb_key)

        with (index_dir / "raptor_tree.pkl").open("wb") as f:
            pickle.dump(
                {
                    "tree": self.tree,
                    "leaf_sources": self.leaf_sources,
                    "node_titles": self.node_titles,
                    "emb_key": emb_key,
                },
                f,
            )
        return {
            "reduction_dimension_effective": eff_dim,
            **self.tree_stats(),
        }

    def tree_stats(self) -> dict:
        """Thống kê cấu trúc cây RAPTOR theo từng tầng (phục vụ phân tích chi phí và báo cáo)."""
        layer_counts = {str(layer): len(nodes) for layer, nodes in sorted(self.tree.layer_to_nodes.items())}
        n_leaf = len(self.leaf_sources)
        n_total = len(self.tree.all_nodes)
        return {
            "n_leaf_nodes": n_leaf,
            "n_summary_nodes": max(0, n_total - n_leaf),
            "n_total_nodes": n_total,
            "num_layers": self.tree.num_layers,
            "layer_counts": layer_counts,
        }

    def _prepare_arrays(self, emb_key: str) -> None:
        """Chuẩn hoá ma trận embedding mọi nút và dựng bảng tra cứu nhanh phục vụ truy hồi vector."""
        self.node_layer: dict[int, int] = {}
        for layer, nodes in self.tree.layer_to_nodes.items():
            for n in nodes:
                self.node_layer[n.index] = layer
        self.node_list = [self.tree.all_nodes[k] for k in sorted(self.tree.all_nodes)]
        self.idx_to_pos = {n.index: pos for pos, n in enumerate(self.node_list)}
        if self.node_list:
            # Chuẩn hoá L2 toàn bộ vector nút để tính cosine similarity bằng 1 phép nhân ma trận
            self.node_emb = _normalize([n.embeddings[emb_key] for n in self.node_list])
        else:
            self.node_emb = np.zeros((0, self.c.embedder.dim), dtype=np.float32)
        self._memo_sources: dict[int, list[str]] = {}
        self._node_bm25 = None
        self._doc_leaf_pos: dict[str, list[int]] = defaultdict(list)
        for leaf_idx, src_doc_id in self.leaf_sources.items():
            if leaf_idx in self.idx_to_pos:
                self._doc_leaf_pos[src_doc_id].append(self.idx_to_pos[leaf_idx])

    def _load_from(self, work_dir: Path) -> None:
        """Nạp cây RAPTOR từ ``raptor_tree.pkl`` trong ``work_dir`` và chuẩn bị ma trận tìm kiếm."""
        _import_raptor()
        with (work_dir / "raptor_tree.pkl").open("rb") as f:
            obj = pickle.load(f)
        self.tree = obj["tree"]
        self.leaf_sources = obj["leaf_sources"]
        self.node_titles = obj.get("node_titles", {})
        self._prepare_arrays(obj.get("emb_key", "default"))

    def _load(self, index_dir: Path):
        """Nạp cây từ thư mục dùng chung (ưu tiên đường dẫn tương đối) hoặc thư mục hiện tại."""
        shared = self._shared_dir("raptor_tree.pkl")
        if shared is not None:
            self._load_from(shared)
            return
        if (index_dir / "shared_from.json").exists():
            info = read_json(index_dir / "shared_from.json")
            rel = info.get("rel_path")
            cand = (PROJECT_ROOT / rel) if rel else Path(info["path"])
            target = cand if cand.exists() else Path(info["path"])
            self._load_from(target)
        else:
            self._load_from(index_dir)

    def _node_to_item(self, node, score: float, all_sims: np.ndarray | None = None) -> RetrievedItem:
        """Chuyển một nút cây RAPTOR thành :class:`RetrievedItem` kèm ``source_doc_ids`` đã xếp hạng."""
        layer = self.node_layer.get(node.index, 0)
        srcs = list(_leaf_doc_ids(node.index, self.tree.all_nodes, self.leaf_sources, self._memo_sources))
        # Với nút tóm tắt gom nhiều tài liệu, xếp hạng các source_doc_id theo độ tương đồng lá cao nhất với câu hỏi
        if layer > 0 and len(srcs) > 1 and all_sims is not None:
            srcs.sort(
                key=lambda did: max((float(all_sims[p]) for p in self._doc_leaf_pos.get(did, ())), default=-1.0),
                reverse=True,
            )
        kind = "chunk" if layer == 0 else "summary"
        title = self.node_titles.get(node.index) or (f"RAPTOR summary (layer {layer}, {len(srcs)} docs)")
        return RetrievedItem(
            text=node.text,
            source_doc_ids=srcs,
            score=score,
            kind=kind,
            title=title,
            meta={"node_index": node.index, "layer": layer, "n_source_docs": len(srcs)},
        )

    def _ensure_node_bm25(self):
        """Khởi tạo lười chỉ mục BM25 trên toàn bộ nút cây cho chế độ ``hybrid_collapsed``."""
        if self._node_bm25 is None:
            from rank_bm25 import BM25Okapi

            from .bm25 import tokenize

            corpus = [tokenize(n.text) for n in self.node_list]
            if not any(corpus):
                return None
            self._node_bm25 = BM25Okapi(
                corpus,
                k1=float(self.params.get("bm25_k1", 1.5)),
                b=float(self.params.get("bm25_b", 0.75)),
            )
        return self._node_bm25

    def _retrieve_hybrid_collapsed(self, query: str, top_k: int, all_sims: np.ndarray) -> RetrievalResult:
        """Cải tiến: kết hợp Dense + BM25 RRF trên toàn bộ cây RAPTOR và neo giữ nút lá gốc."""
        from .bm25 import tokenize
        from .hybrid import rrf_fuse

        cand_k = min(len(self.node_list), int(self.params.get("candidates", max(top_k * 4, 25))))
        r_dense = [int(i) for i in np.argsort(-all_sims, kind="stable")[:cand_k]]
        rankings = [r_dense]
        weights = [float(self.params.get("dense_weight", 1.0))]

        bm25 = self._ensure_node_bm25()
        if bm25 is not None:
            bm25_scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=np.float32)
            if bm25_scores.size and float(bm25_scores.max()) > 0.0:
                rankings.append([int(i) for i in np.argsort(-bm25_scores, kind="stable")[:cand_k]])
                weights.append(float(self.params.get("bm25_weight", 0.7)))

        fused = rrf_fuse(rankings, k=int(self.params.get("rrf_k", 60)), weights=weights)
        chosen = list(fused[:top_k])

        # Neo giữ tối thiểu `min_leaf_items` nút lá gốc thay cho các nút tóm tắt cuối danh sách khi cần chi tiết
        min_leaf = int(self.params.get("min_leaf_items", 1)) if top_k >= 3 else 0
        if min_leaf > 0:
            is_leaf = lambda pos: self.node_layer.get(self.node_list[pos].index, 0) == 0
            leaf_count = sum(1 for pos, _ in chosen if is_leaf(pos))
            if leaf_count < min_leaf:
                seen_pos = {pos for pos, _ in chosen}
                extra_leaves = [(pos, sc) for pos, sc in fused[top_k:] if pos not in seen_pos and is_leaf(pos)]
                non_leaf_slots = [idx for idx in range(len(chosen) - 1, -1, -1) if not is_leaf(chosen[idx][0])]
                for leaf_entry, slot in zip(extra_leaves[: min_leaf - leaf_count], non_leaf_slots):
                    chosen[slot] = leaf_entry

        items = [self._node_to_item(self.node_list[pos], float(score), all_sims) for pos, score in chosen]
        layers = [int(it.meta.get("layer", 0)) for it in items]
        return RetrievalResult(
            items,
            extra={
                "mode": "hybrid_collapsed",
                "num_layers": self.tree.num_layers,
                "layers": layers,
                "min_leaf_items": min_leaf,
            },
        )

    def _retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Truy hồi trên cây RAPTOR theo chế độ ``collapsed``, ``traversal`` hoặc ``hybrid_collapsed``."""
        if not self.node_list or top_k <= 0:
            return RetrievalResult([])
        mode = _normalize_mode(self.params.get("mode", "collapsed"))
        q = self.c.embedder.encode([query], is_query=True)[0]
        all_sims = self.node_emb @ q

        if mode == "hybrid_collapsed":
            return self._retrieve_hybrid_collapsed(query, top_k, all_sims)

        if mode == "traversal" and self.tree.num_layers > 0:
            # Duyệt từ tầng cao nhất xuống tầng 0, mỗi tầng chọn branch_k nút gần câu hỏi nhất
            default_branch = max(2, math.ceil(top_k / (self.tree.num_layers + 1)), top_k // 2)
            branch_k = int(self.params.get("branch_k", default_branch))
            current = list(self.tree.layer_to_nodes[self.tree.num_layers])
            best_by_idx: dict[int, tuple[object, float]] = {}
            for _layer in range(self.tree.num_layers, -1, -1):
                if not current:
                    break
                sims = np.asarray([float(all_sims[self.idx_to_pos[n.index]]) for n in current])
                order = np.argsort(-sims, kind="stable")[:branch_k]
                chosen = [current[int(i)] for i in order]
                for i in order:
                    node = current[int(i)]
                    sim = float(sims[int(i)])
                    prev = best_by_idx.get(node.index)
                    if prev is None or sim > prev[1]:
                        best_by_idx[node.index] = (node, sim)
                nxt_ids = {int(ch) for n in chosen for ch in (n.children or [])}
                current = [self.tree.all_nodes[i] for i in sorted(nxt_ids) if i in self.tree.all_nodes]
            selected = sorted(best_by_idx.values(), key=lambda x: -x[1])
            items = [self._node_to_item(n, s, all_sims) for n, s in selected[:top_k]]
            layers = [int(it.meta.get("layer", 0)) for it in items]
            return RetrievalResult(
                items,
                extra={"mode": mode, "branch_k": branch_k, "num_layers": self.tree.num_layers, "layers": layers},
            )

        # Mặc định: collapsed tree — xếp hạng toàn bộ nút (lá + tóm tắt) theo cosine
        order = np.argsort(-all_sims, kind="stable")[:top_k]
        items = [self._node_to_item(self.node_list[int(i)], float(all_sims[int(i)]), all_sims) for i in order]
        layers = [int(it.meta.get("layer", 0)) for it in items]
        return RetrievalResult(items, extra={"mode": "collapsed", "num_layers": self.tree.num_layers, "layers": layers})
