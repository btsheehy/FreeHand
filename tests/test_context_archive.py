import json

from fakes import FakeResponses, load_runtime, make_session, say
from freehand import recall, session


def test_archive_survives_edits_and_resume(tmp_path):
    mod = load_runtime(tmp_path / 's')
    a = mod.Agent(tmp_path / 's')
    a.items = [{'role': 'user', 'content': 'original secret phrase'}]
    a.save_transcript()
    a.items.append({'role': 'assistant', 'content': 'unsaved tail'})
    (a.h / 'transcript.json').write_text(json.dumps({'items': [{'role': 'user', 'content': 'short'}]}))
    a.load_transcript_if_edited('mid-turn')
    a.save_transcript()
    b = mod.Agent(a.h)
    b.items = a.items + [{'role': 'user', 'content': 'after restart'}]
    b.save_transcript()
    text = (a.h / 'context_archive.jsonl').read_text()
    assert 'original secret phrase' in text and 'unsaved tail' in text and 'after restart' in text
    assert (a.h / 'context_archive.jsonl').stat().st_mode & 0o777 == 0o600
    assert 'original secret phrase' not in (a.h / 'transcript.json').read_text()


def test_recall_uses_model_without_tools_and_searches_all_chunks(tmp_path, monkeypatch):
    srv = FakeResponses([[say('found evidence')], [say('nothing else')]])
    try:
        h = make_session(tmp_path, srv.url + '/v1')
        (h / 'context_archive.jsonl').write_text('A' * 100 + 'B' * 100)
        monkeypatch.setattr(recall, 'CHUNK', 100)
        result = recall.search(h, 'what happened?')
    finally:
        srv.close()
    assert len(result) == 2 and 'found evidence' in result[0]
    assert all(req['model'] == 'subq/subq-savant-1.4' for req in srv.requests)
    assert all(not req.get('tools') for req in srv.requests)
    assert 'A' * 100 in json.dumps(srv.requests[0]) and 'B' * 100 in json.dumps(srv.requests[1])


def test_builtin_skill_discoverable_without_project(tmp_path, monkeypatch):
    monkeypatch.setattr(session.auth, 'home', lambda: tmp_path / 'home')
    assert any(s['name'] == 'context-recall' for s in session.skills(tmp_path, project=False))
