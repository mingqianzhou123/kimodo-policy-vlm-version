"""Experiment 3-11 on Arena: what the two switches did in a run (read-only; 3-10's logs, 905f951).

Per run: success and steps (episode.json); every stop of stop-on-contact (``loop/contact-guard.jsonl`` event ``stop``)
with its time, command index, the command's type and its ordinal among the run's ``hand_pose`` commands, hand,
force, ``from_start_m`` (stopped < 1 cm from the command's start = "did not get going"), ``to_target_m``; whether the
stop's time lies inside that command's start / end in ``commands.jsonl`` (the row-to-command check: 3-10 tags the
rows by the order HEFT consumes them, not tested on Arena) and whether ``steps.jsonl``'s ``hand_force_n`` of that hand
at that time is above the threshold; disarm / re-arm events; the grip hold's squeezes and translations
(``loop/grip-hold.jsonl``; translations marked rewritten counted).

Usage: p3e11_switches.py [--names NAME,...] RUN_DIR [RUN_DIR ...]
  --names: labels for hand_pose ordinals (default: the reference's via,over,pre,squeeze,lift)
"""
import json
import sys
from pathlib import Path


def rows(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def read(run, names):
    run = Path(run)
    ep = json.loads((run/'episode.json').read_text()) if (run/'episode.json').exists() else {}
    cmds = rows(run/'loop'/'commands.jsonl')
    starts = {r['index']: r for r in cmds if r.get('kind') == 'start'}
    ends = {r['index']: r for r in cmds if r.get('kind') == 'end'}
    ordinal, k = {}, 0
    for i in sorted(starts):
        if starts[i]['type'] == 'hand_pose':
            k += 1
            ordinal[i] = k
    steps = rows(run/'loop'/'steps.jsonl')
    times = [s['time'] for s in steps]

    def force_at(t, side):
        j = min(range(len(times)), key=lambda n: abs(times[n]-t)) if times else None
        return None if j is None or 'hand_force_n' not in steps[j] else steps[j]['hand_force_n'][0 if side == 'left' else 1]

    guard = rows(run/'loop'/'contact-guard.jsonl')
    grip = rows(run/'loop'/'grip-hold.jsonl')
    out = {'run': run.name, 'success': ep.get('success'), 'steps': ep.get('episode_steps'), 'stops': [],
           'disarmed': sum(e.get('event') == 'disarmed' for e in guard),
           'rearmed': sum(e.get('event') == 'rearmed' for e in guard),
           'rearm_steps': sorted({e.get('steps') for e in guard if e.get('event') == 'rearmed'}),
           'squeeze': [(round(e['time'], 2), e.get('applied'), e.get('refused')) for e in grip if e.get('event') == 'squeeze'],
           'translate': sum(e.get('event') == 'translate' for e in grip),
           'rewritten': sum(e.get('event') == 'translate' and bool(e.get('rewritten')) for e in grip)}
    for e in guard:
        if e.get('event', 'stop') != 'stop':
            continue
        i = e.get('command')
        s, en = starts.get(i), ends.get(i)
        inside = s is not None and s['time'] <= e['time'] <= (en['time'] if en else float('inf'))
        n = ordinal.get(i)
        label = names[n-1] if n and n <= len(names) else (f'hand_pose #{n}' if n else (s or {}).get('type'))
        f = force_at(e['time'], e['side'])
        out['stops'].append({'t': round(e['time'], 2), 'cmd': i, 'what': label, 'side': e['side'],
                             'force': round(e['force_n'], 2), 'from_start_cm': None if e.get('from_start_m') is None
                             else round(100*e['from_start_m'], 1), 'to_target_cm': None if e.get('to_target_m') is None
                             else round(100*e['to_target_m'], 1), 'inside_cmd': inside,
                             'step_force_above': None if f is None else f > e['threshold_n']})
    return out


def main(argv):
    names = ['via', 'over', 'pre', 'squeeze', 'lift']
    if argv and argv[0] == '--names':
        names, argv = argv[1].split(','), argv[2:]
    tot = {'stops': 0, 'not_started': 0, 'outside': 0, 'force_mismatch': 0, 'rewritten': 0, 'success': 0}
    for run in argv:
        r = read(run, names)
        print(f"{r['run']}: success {r['success']} steps {r['steps']} | stops {len(r['stops'])} | disarmed {r['disarmed']} "
              f"rearmed {r['rearmed']} (steps {r['rearm_steps']}) | squeeze {r['squeeze']} | translate {r['translate']} "
              f"rewritten {r['rewritten']}")
        for s in r['stops']:
            print('   ', s)
        tot['stops'] += len(r['stops'])
        tot['not_started'] += sum(s['from_start_cm'] is not None and s['from_start_cm'] < 1 for s in r['stops'])
        tot['outside'] += sum(not s['inside_cmd'] for s in r['stops'])
        tot['force_mismatch'] += sum(s['step_force_above'] is False for s in r['stops'])
        tot['rewritten'] += r['rewritten']
        tot['success'] += bool(r['success'])
    print('TOTAL', json.dumps(tot), 'runs', len(argv))


if __name__ == '__main__':
    main(sys.argv[1:])
