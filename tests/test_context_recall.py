import json

import pytest

from fakes import FakeResponses, make_session, say
from freehand import recall
from freehand.runtime import calltrace


def trace_for(h):
    trace = calltrace.Trace(calltrace.trace_dir(h))
    old = {'role': 'user', 'content': 'original blue heron'}
    later = {'role': 'user', 'content': 'shortened context'}
    n = trace.request({'input': [old], 'model': 'original'}, 'input', 1)
    trace.response(n, True, output=[{'role': 'assistant', 'content': 'first answer'}])
    trace.edit(1, 'mid-turn', [old], [later])
    trace.request({'input': [later], 'model': 'original'}, 'input', 2)
    return trace


def test_trace_includes_pruned_and_new_context(tmp_path):
    h = tmp_path / 'session'
    h.mkdir()
    trace_for(h)
    records = recall.trace_records(h)
    text = ''.join(records)
    assert 'original blue heron' in text and 'shortened context' in text and 'first answer' in text
    assert 'blob=' in text and 'request=1' in text and 'edit' in text
    assert text.count('original blue heron') == 1
    assert not (h / 'context_archive.jsonl').exists()


def test_recall_model_selects_broad_or_targeted_search(tmp_path):
    srv = FakeResponses([[say('{"mode":"all"}')], [say('blue heron')],
                         [say('{"mode":"grep","query":"blue heron"}')], [say('blue heron')]])
    try:
        h = make_session(tmp_path, srv.url + '/v1')
        trace_for(h)
        result = recall.search(h, 'what happened?')
        assert len(result) == 1 and 'blue heron' in result[0]
        assert all(req['model'] == 'subq/subq-savant-1.4' and not req.get('tools') for req in srv.requests)
        body = json.dumps(srv.requests[1])
        assert 'original blue heron' in body and 'shortened context' in body and 'first answer' in body
        assert recall.search(h, 'What is blue heron?')
        filtered = json.dumps(srv.requests[3])
        assert 'original blue heron' in filtered and 'shortened context' not in filtered
    finally:
        srv.close()


def test_grep_miss_and_irrelevant_answer_fall_back_to_all(tmp_path):
    srv = FakeResponses([[say('{"mode":"grep","query":"missing"}')], [say('broad answer')],
                         [say('{"mode":"grep","query":"blue heron"}')], [say('NOT_FOUND')],
                         [say('broad answer')]])
    try:
        h = make_session(tmp_path, srv.url + '/v1')
        trace_for(h)
        assert 'broad answer' in recall.search(h, 'find missing')[0]
        assert 'shortened context' in json.dumps(srv.requests[1])
        assert 'broad answer' in recall.search(h, 'find blue heron')[0]
        assert 'shortened context' in json.dumps(srv.requests[4])
    finally:
        srv.close()


def test_invalid_strategy_defaults_to_all(tmp_path):
    srv = FakeResponses([[say('not JSON')], [say('found')]])
    try:
        h = make_session(tmp_path, srv.url + '/v1')
        trace_for(h)
        assert 'found' in recall.search(h, 'question')[0]
        assert 'original blue heron' in json.dumps(srv.requests[1])
    finally:
        srv.close()


def test_chunking_and_missing_trace(tmp_path):
    h = tmp_path / 'session'
    h.mkdir()
    with pytest.raises(FileNotFoundError):
        recall.trace_records(h)
    with pytest.raises(ValueError):
        recall.search(h, 'question', max_chars=0)
    trace_for(h)
    srv = FakeResponses([[say('{"mode":"all"}')]] + [[say('one')] for _ in range(50)])
    try:
        (h / 'config.json').write_text(json.dumps({'api_base': srv.url + '/v1', 'model': 'fake'}))
        result = recall.search(h, 'question', max_chars=100)
        assert len(result) > 1
        assert len(srv.requests) == len(result) + 1
    finally:
        srv.close()
