"""Offline checks with the existing document schema and per-method indexes."""
import copy
import json
import shutil

import numpy as np
import pytest

from trirag.config import DEFAULTS, load_config
from trirag.data.schema import Document
from trirag.embeddings import HashEmbedder
from trirag.llm.base import CachedLLM, SQLiteCache
from trirag.llm.fake import FakeBackend
from trirag.retrievers import Components, make_retriever
from trirag.retrievers.base import RetrievalResult
from trirag.retrievers.bm25 import _item


@pytest.fixture
def components(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    cfg['paths'] = {k: str(tmp_path / k) for k in cfg['paths']}
    return Components(cfg, embedder=HashEmbedder(128))


@pytest.fixture
def docs():
    return [Document(doc_id='a', title='Paris', text='Paris is the capital of France.'),
            Document(doc_id='b', title='France', text='France is in Europe.')]


def test_hybrid_reranker_and_reload(tmp_path, components, docs, monkeypatch):
    from trirag.retrievers import hybrid

    class Reranker:
        def predict(self, pairs, **kwargs):
            return np.array([[float('Europe' in text)] for _, text in pairs])

    monkeypatch.setattr(hybrid, 'get_reranker', lambda *a: Reranker())
    params = {'type': 'hybrid', 'rerank': True, 'candidates': 2, 'rerank_pool': 2}
    r = make_retriever('hybrid', params, components)
    r.build_index(docs, tmp_path / 'hybrid')
    r2 = make_retriever('hybrid', params, components)
    r2.load(tmp_path / 'hybrid')
    assert r2.retrieve('Paris', 2).ranked_doc_ids() == ['b', 'a']
    r2.params['candidates'] = 0
    assert r2.retrieve('Paris', 2).items == []


def test_ircot_one_round_and_portable_reload(tmp_path, components, docs):
    r = make_retriever('ircot', {'max_rounds': 1}, components)
    r.build_index(docs, tmp_path / 'original')
    expected = r.dense.retrieve('Paris', 2).ranked_doc_ids()
    shutil.move(str(tmp_path / 'original'), str(tmp_path / 'moved'))
    r2 = make_retriever('ircot', {'max_rounds': 1}, components)
    r2.load(tmp_path / 'moved')
    result = r2.retrieve('Paris', 2)
    assert result.ranked_doc_ids() == expected
    assert result.extra['llm_calls'] == 0
    assert result.extra['retrieval_rounds'] == 1


@pytest.mark.parametrize('mode,reason,rounds,calls', [
    ('done', 'sufficient_evidence', 1, 1),
    ('two_hop', 'sufficient_evidence', 2, 2),
    ('no_new', 'no_new_evidence', 2, 1),
    ('repeat', 'repeated_query', 1, 1),
    ('empty', 'empty_query', 1, 1),
])
def test_ircot_stops_and_sources(tmp_path, components, docs, monkeypatch, mode, reason, rounds, calls):
    def respond(prompt, system):
        done = mode == 'done' or (mode == 'two_hop' and 'Previous sentences:\nnext evidence' in prompt)
        sentence = 'Paris' if mode == 'repeat' else '' if mode == 'empty' else 'next evidence'
        return json.dumps({'sentence': sentence, 'done': done})

    components.answer_llm = CachedLLM(FakeBackend(respond), SQLiteCache(tmp_path / 'steps.sqlite'))
    r = make_retriever('ircot', {}, components)
    r.build_index(docs, tmp_path / 'ircot')

    def retrieve(query, top_k):
        doc = docs[0] if query == 'Paris' or mode == 'no_new' else docs[1]
        return RetrievalResult([_item(doc, 1.0)])

    monkeypatch.setattr(r.dense, 'retrieve', retrieve)
    result = r.retrieve('Paris', 2)
    assert result.extra['stop_reason'] == reason
    assert result.extra['retrieval_rounds'] == rounds
    assert result.extra['llm_calls'] == calls
    assert set(result.ranked_doc_ids()) <= {'a', 'b'}
    if mode == 'two_hop':
        assert result.ranked_doc_ids() == ['a', 'b']
        assert result.extra['trace'][1]['query'] == 'next evidence'


def test_ircot_rejects_invalid_json(tmp_path, components, docs):
    components.answer_llm = CachedLLM(FakeBackend(lambda p, s: 'invalid'), SQLiteCache(tmp_path / 'bad.sqlite'))
    r = make_retriever('ircot', {}, components)
    r.build_index(docs, tmp_path / 'ircot')
    with pytest.raises(ValueError):
        r.retrieve('Paris', 2)


def test_baseline_config_enables_bge_and_ircot():
    from trirag.utils import PROJECT_ROOT
    cfg = load_config(PROJECT_ROOT / 'configs/hotpot_baseline.yaml')
    assert cfg['methods']['hybrid']['rerank'] is True
    assert cfg['methods']['hybrid']['reranker_model'] == 'BAAI/bge-reranker-v2-m3'
    assert cfg['methods']['ircot']['max_rounds'] == 5

    assert set(cfg['methods']) == {'bm25', 'dense', 'hybrid', 'ircot'}
    assert cfg['experiment'] == 'hotpot_common'
    assert 'processed_path' not in cfg['dataset']
