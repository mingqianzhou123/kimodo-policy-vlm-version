"""Experiment 14's own checks: how each cell's prompt is built from cell B's, the configuration entries, the reading
bands. No simulator, no Codex."""
import json
from pathlib import Path

import pytest

import exp5_write_program as wp
import p3e14_analysis as an
import p3e14_write as w
from kimodo_vla.agent.commander import load_config

HERE = Path(__file__).resolve().parent
BASE = ('Intro\n\nTHE ROBOT\n- About 1.3 m tall. Standing, its pelvis is about 0.78 m above the floor; the shoulders are '
        'about 0.3 m above the pelvis and 0.2 m to either side of its centre line.\n- Each arm reaches about 0.55 m from '
        'its shoulder. The hands can only open or close.\n\nSAMPLE OBSERVATIONS\n{"a": 1}\n')


def test_appended_prompt_is_the_base_plus_header_and_text(tmp_path):
    (tmp_path/'layer2_text.txt').write_text('1. First note.\n2. Second note.\n\n')
    prompt = w.prompt_for('l2', BASE, tmp_path)
    assert prompt == BASE+'\n'+w.NOTES_HEADER+'1. First note.\n2. Second note.\n'
    assert prompt.startswith(BASE) and w.prompt_for('l2r', BASE, tmp_path) == prompt
    (tmp_path/'capability_table.txt').write_text('reach 0.4 m: x')
    probe = w.prompt_for('probe', BASE, tmp_path)
    assert probe == BASE+'\n'+w.CAPABILITY_HEADER+'reach 0.4 m: x\n'
    assert w.describe('probe', BASE, probe)['starts_with_base']


def test_replaced_prompt_changes_only_the_listed_sentences(tmp_path):
    reps = [{'old': 'Each arm reaches about 0.55 m from its shoulder.', 'new': 'Each wrist reaches about 0.38 m from its shoulder.'},
            {'old': '0.2 m to either side of its centre line', 'new': '0.10 m to either side of its centre line'}]
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': reps}))
    prompt = w.prompt_for('dim', BASE, tmp_path)
    assert [n for n, _, _ in w.changed_lines(BASE, prompt)] == [4, 5]
    assert '0.38 m' in prompt and '0.55' not in prompt and prompt.count('\n') == BASE.count('\n')
    assert prompt.replace(reps[0]['new'], reps[0]['old']).replace(reps[1]['new'], reps[1]['old']) == BASE
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': [{'old': 'not in the prompt', 'new': 'x'}]}))
    with pytest.raises(SystemExit):
        w.prompt_for('dim', BASE, tmp_path)
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': [{'old': 'about', 'new': 'x'}]}))
    with pytest.raises(SystemExit):        # occurs more than once
        w.prompt_for('dim', BASE, tmp_path)


def test_base_prompt_must_be_cell_bs(tmp_path, monkeypatch):
    (tmp_path/'p.txt').write_text(BASE)
    with pytest.raises(SystemExit):
        w.base_prompt(tmp_path/'p.txt')
    monkeypatch.setattr(w, 'B_SHA256', w.sha(BASE)[:16])
    assert w.base_prompt(tmp_path/'p.txt') == BASE


def test_selfcheck_text_and_headers_are_the_written_ones():
    source = (Path(wp.__file__)).read_text()
    assert "'Your program was loaded and called on the sample observations given above (nothing was simulated). '" in source
    assert "'```python code block.'" in source
    assert w.SELFCHECK_FIX.format(errors='E') == ('Your program was loaded and called on the sample observations given above '
                                                  '(nothing was simulated). It failed:\n\nE\n\nFix it and reply with the whole '
                                                  'program in one ```python code block.')
    readme = (HERE/'README.md').read_text()
    for header in (w.NOTES_HEADER, w.CAPABILITY_HEADER):
        for line in header.strip().split('\n'):
            assert line in readme


def test_entries_are_program_b_with_another_folder():
    config = load_config(HERE/'p3e14_harness.json')
    b = config['commanders']['program_b']
    for cell in list(w.CELLS)+['dv8', 'dno1', 'dno2', 'dno3', 'blind', 'blind2']:
        e = config['commanders'][f'program_{cell}']
        assert e['cell'] == cell
        for key in ('kind', 'arm', 'tool', 'limits_from', 'planner'):
            assert e[key] == b[key]
        for key in ('file', 'thresholds'):
            assert (Path(e['_dir'])/e[key]).resolve() == (Path(b['_dir'])/b[key]).resolve()
        assert set(e)-{'_about', '_dir'} == set(b)-{'_about', '_dir'}


def test_layer2_text_has_no_code_and_maps_to_entries():
    text = (HERE/'layer2_text.txt').read_text()
    lines = [x for x in text.split('\n') if x.strip()]
    assert len(lines) == 15 and all(x.split('.')[0] == str(i+1) for i, x in enumerate(lines))
    for banned in ('def ', 'import ', '==', '`', '_', 'shelf', 'table', 'board', 'box'):
        assert banned not in text


def test_bands():
    assert an.band(8, 0, 8, 0, 30) == '有用'
    assert an.band(7, 0, 7, 0, 30) == '说明不了'
    assert an.band(4, 0, 4, 0, 30) == '说明不了'
    assert an.band(3, 0, 3, 0, 30) == '≤ 3 个'
    assert an.band(0, 0, 0, 0, 30) == '≤ 3 个'
