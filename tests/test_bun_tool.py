from __future__ import annotations

import shutil

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, say, transcript
from freehand import control, export, session

pytestmark = pytest.mark.skipif(shutil.which('bun') is None, reason='Bun not installed')


def test_bun_multistep_execution_and_history(tmp_path):
    code = "await Bun.write('created.txt', 'hello'); console.log((await Bun.file('created.txt').text()).toUpperCase())"
    srv = FakeResponses([[call('bun', 1, code=code, description='Create and read a file')], [say('done')]])
    try:
        h = make_session(tmp_path, srv.url + '/v1')
        a = load_runtime(h).Agent(h)
        events = []
        a.observer = lambda k, d: events.append((k, d))
        assert a.run() == 0
    finally:
        srv.close()
    assert (tmp_path / 'work' / 'created.txt').read_text() == 'hello'
    assert 'HELLO' in next(x['output'] for x in transcript(h) if x.get('type') == 'function_call_output')
    assert [t['name'] for t in srv.requests[0]['tools']] == ['bash', 'bun']
    assert any(k == 'tool_start' and d['name'] == 'bun' and d.get('output') for k, d in events)
    entry = next(e for e in export.timeline(h) if e['kind'] == 'bun')
    assert 'HELLO' in export.bash_output(entry)
    assert 'HELLO' in session.export_markdown(h)
    assert 'HELLO' in export.export_html(h)
    assert any(e.get('name') == 'bun' and 'HELLO' in e.get('output', '') for e in control.history(h))


def test_bun_failure_timeout_validation_and_hook(tmp_path):
    h = tmp_path / 'session'
    a = load_runtime(h).Agent(h)
    a.cfg['workdir'] = str(tmp_path)
    assert '[exit 7' in a.tool_bun({'code': 'process.exit(7)'}, 1)
    assert 'large script worked' in a.tool_bun({'code': '/*' + 'x' * 150000 + '*/ console.log(\"large script worked\")'}, 5)
    assert 'killed after 1s' in a.tool_bun({'code': 'await Bun.sleep(10000)', 'timeout_s': 1}, 2)
    assert 'between 1 and 86400' in a.tool_bun({'code': '', 'timeout_s': 0}, 3)
    seen = []
    a.pre_bash_hook = lambda cmd: seen.append(cmd) or 'blocked'
    assert 'blocked by hook' in a.tool_bun({'code': "console.log('hi')"}, 4)
    assert seen and seen[0].startswith('bun --eval ')
    assert 'missing or invalid' in load_runtime(h).invalid_arguments('bun', {'code': 1})


def test_bun_missing_is_reported(tmp_path, monkeypatch):
    mod = load_runtime(tmp_path / 's')
    a = mod.Agent(tmp_path / 's')
    a.cfg['workdir'] = str(tmp_path)
    monkeypatch.setattr(mod.shutil, 'which', lambda name: None)
    assert 'executable not found' in a.tool_bun({'code': 'console.log(1)'}, 1)

@pytest.mark.parametrize('provider', ['openai-chat', 'anthropic'])
def test_bun_call_on_other_providers(tmp_path, provider):
    from fake_providers import FakeAnthropic, FakeChat, text, tool_use
    from test_progress_updates import agent

    args = {'code': "console.log('cross-provider bun')", 'description': 'Check Bun output'}
    script = ([[tool_use('bun', 1, **args)], [text('Done')]] if provider == 'anthropic' else
              [{'tool_calls': [('bun', args)]}, {'content': 'Done'}])
    srv = (FakeAnthropic if provider == 'anthropic' else FakeChat)(script)
    try:
        a = agent(tmp_path, srv, provider)
        seen = []
        a.observer = lambda kind, data: seen.append((kind, data))
        assert a.submit('check') == ('replied', 'Done')
        assert 'cross-provider bun' in next(d['result'] for k, d in seen if k == 'tool_end')
        schemas = [t.get('function', t) for t in srv.requests[0]['tools']]
        spec = next(t for t in schemas if t['name'] == 'bun')
        assert spec.get('parameters', spec.get('input_schema'))['required'] == ['code', 'description']
    finally:
        srv.close()
