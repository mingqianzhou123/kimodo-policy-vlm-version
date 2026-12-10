"""Batch 3, experiment 1, offline: the program runner can be pointed at another version of a cell's program (off by
default), and this experiment's two entries are experiment 5's program_c / program_d with only that changed."""
import copy
import json
from pathlib import Path
import types

import pytest

from kimodo_vla.agent.commander import load_config

HERE = Path(__file__).resolve().parent
CONFIG = HERE/'p3e1_harness.json'
EXP5 = HERE.parents[1]/'pilot_experiments2'/'experiment5'/'exp5_harness.json'

DRAFT = 'def act(observation, error):\n    return {"type": "turn", "left_deg": 10}\n'
FINAL = 'def act(observation, error):\n    return None\n'


def cell_folder(root, cell):
    folder = root/cell
    (folder/'versions').mkdir(parents=True)
    (folder/'program.py').write_text(FINAL)
    (folder/'versions'/'v8.py').write_text(FINAL)
    (folder/'versions'/'v0.py').write_text(DRAFT)
    return folder


def obs0():
    import test_exp4_ladder as t4
    return copy.deepcopy(t4.OBS0)


def test_program_path_default_is_unchanged(monkeypatch, tmp_path):
    from exp5_program import program_path
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path))
    assert program_path('c') == program_path('c', None) == tmp_path/'c'/'program.py'
    assert program_path('d', 'versions/v0.py') == tmp_path/'d'/'versions'/'v0.py'


@pytest.mark.parametrize('bad', ['../a/program.py', '/etc/passwd.py', 'versions/../../x.py', 'versions/v0.txt'])
def test_program_file_stays_inside_the_cell_folder(monkeypatch, tmp_path, bad):
    from exp5_program import program_path
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path))
    with pytest.raises(ValueError):
        program_path('c', bad)


def test_experiment_5_entries_still_load_program_py(monkeypatch, tmp_path):
    from exp5_arms import make_commander
    cell_folder(tmp_path, 'c')
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path))
    config = load_config(EXP5)
    assert all('program_file' not in v for v in config['commanders'].values())
    commander = make_commander(config['commanders']['program_c'], config, None, 'pp_box')
    assert commander.path == tmp_path/'c'/'program.py'
    assert commander.next(obs0())['command']['type'] == 'done'      # FINAL


def test_entries_are_experiment_5s_with_only_the_program_file_changed():
    ours, theirs = load_config(CONFIG), load_config(EXP5)
    for key in ('budgets', 'limits', 'tasks', 'planner'):
        assert ours[key] == theirs[key]
    assert {k: v for k, v in ours['commanders'].items() if k in theirs['commanders']} == theirs['commanders']
    assert sorted(set(ours['commanders'])-set(theirs['commanders'])) == ['program_c_v0', 'program_d_v0']
    for cell in 'cd':
        new, old = ours['commanders'][f'program_{cell}_v0'], theirs['commanders'][f'program_{cell}']
        assert new['program_file'] == 'versions/v0.py'
        for key in ('file', 'thresholds'):         # the same files, written relative to each configuration's folder
            assert (Path(new['_dir'])/new[key]).resolve() == (Path(old['_dir'])/old[key]).resolve()
        drop = {'program_file', '_about', '_dir', 'file', 'thresholds'}
        assert {k: v for k, v in new.items() if k not in drop} == {k: v for k, v in old.items() if k not in drop}


@pytest.mark.parametrize('cell, tool', [('c', False), ('d', True)])
def test_v0_entries_run_the_draft_and_record_it(monkeypatch, tmp_path, cell, tool):
    import importlib.util
    folder = cell_folder(tmp_path/'programs', cell)
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path/'programs'))
    config = load_config(CONFIG)
    spec = config['commanders'][f'program_{cell}_v0']
    # built the way serve_oracle.py builds a 'ladder' commander: the module from the entry's file, then make_commander
    module_spec = importlib.util.spec_from_file_location('ladder_exp5_arms_p3e1', Path(spec['_dir'])/spec['file'])
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    commander = module.make_commander(spec, config, None, 'pp_box')
    assert commander.path == folder/'versions'/'v0.py' and commander.tool is tool
    assert commander.limits == {**config['limits'], **config['commanders']['codex_gpt']['limits']}
    run = tmp_path/'run'
    (run/'loop').mkdir(parents=True)
    commander.bind(types.SimpleNamespace(run=run, planner=None))
    assert (run/'loop'/'program.py').read_text() == DRAFT            # the exact program the episode ran
    record = commander.next(obs0())
    assert record['error'] is None and record['command']['type'] == 'turn'
    assert ('geometry_tool' in record) is tool


def test_analysis_pairs():
    import p3e1_analysis as a
    assert [(x, y) for _, x, y in a.MAIN] == [('c_v8', 'c_v0'), ('d_v8', 'd_v0')]
    assert [(x, y) for _, x, y in a.DESCRIBE] == [('c_v0', 'a'), ('d_v0', 'b')]
    assert a.parse_committed('g0r01,g2r09') == {'g0r01', 'g2r09'} and a.parse_committed('') == set()
