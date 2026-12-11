"""Experiment 8: the readings of one OpenDoor run folder (``exp8_thresholds.json``), and a batch summary.

Main reading = Arena's own strict verdict (``episode.json`` success). Side readings from ``loop/steps.jsonl``
(``door.success_parts`` every recorded step): legacy, through, fell, unlocked, the largest leaf angle; and which command
was running when the latch opened (``unlock_during``, from ``loop/commands.jsonl``): ``placing`` (a hand_pose whose
wrist targets are all above the lever's top at the start), ``pressing`` (a hand_pose with a wrist target at or below
it), ``walking``, another command type, ``between`` (no command running) or ``never``.
For the model cell (step 4, ``door_codex`` with the 6 s idle tail after done): ``model_readings`` adds the two
readings - ``cut`` (main: Arena's strict success at or before the moment the model said done, or with no done at all
because Arena ended the episode at success first) and ``tail`` (strict success at any time, i.e. also during the 6 s
after done) - ``ended_before_done`` (Arena ended the episode at success before the model said done; counted as
success by Arena, listed apart), the end reason and the model's usage; ``paired`` compares two cells episode by
episode (exact McNemar) against the threshold in ``exp8_thresholds.json`` (``model_cell.gap``).
Usage: python exp8_judge.py <run folder> [...]   (prints one JSON line per run, then the summary)
"""
import json
import math
import sys
from pathlib import Path

THRESHOLDS = json.loads((Path(__file__).parent/'exp8_thresholds.json').read_text())


def wilson(k, n, z=1.96):
    if n == 0:
        return [0., 1.]
    p, d = k/n, 1+z*z/n
    c, h = (p+z*z/(2*n))/d, z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., c-h), min(1., c+h)]


def judge_rows(success, rows):
    t = THRESHOLDS
    half, strict_c = t['half_width_m']['value'], t['strict_clearance_m']['value']
    parts = [r['door']['success_parts'] for r in rows]
    leaf = [abs(r['door']['leaf_deg']) for r in rows if isinstance(r['door'].get('leaf_deg'), (int, float))]
    inside = [abs(p['x_local']) <= half and p['y_local'] > strict_c for p in parts]
    fell = any(not p['standing'] for p in parts) or any(r.get('fallen') for r in rows)
    unlocked = any(r['door'].get('latch_unlocked') for r in rows)
    if success:
        where = 'success'
    elif fell:
        where = 'fell'
    elif not unlocked:
        where = 'not_unlocked'
    else:
        where = 'leaf_below_60'
    return {'arena_strict': bool(success), 'legacy': any(p['legacy'] for p in parts),
            'through': bool(success) and any(inside), 'fell': fell, 'unlocked': unlocked,
            'max_leaf_deg': max(leaf) if leaf else None, 'where': where, 'steps': len(rows)}


def unlock_during(rows, commands, lever_top_z):
    """The command running when the latch first read unlocked (see the module docstring)."""
    t = next((r['time'] for r in rows if r['door'].get('latch_unlocked')), None)
    if t is None:
        return 'never'
    starts = {c['index']: c for c in commands if c['kind'] == 'start'}
    ends = {c['index']: c['time'] for c in commands if c['kind'] == 'end'}
    for i, c in starts.items():
        if c['time'] <= t < ends.get(i, float('inf')):
            cmd = c['command']
            if cmd['type'] == 'walk':
                return 'walking'
            if cmd['type'] == 'hand_pose':
                low = any(h['position'][2] <= lever_top_z for h in cmd['hands'].values())
                return 'pressing' if low else 'placing'
            return cmd['type']
    return 'between'


def judge(run):
    run = Path(run)
    episode = json.loads((run/'episode.json').read_text())
    rows = [json.loads(l) for l in (run/'loop'/'steps.jsonl').read_text().splitlines() if l.strip()]
    commands = [json.loads(l) for l in (run/'loop'/'commands.jsonl').read_text().splitlines() if l.strip()]
    scene = json.loads((run/'loop'/'scene.json').read_text())
    top = next(o['max'][2] for o in scene['objects'] if o['name'] == 'door_handle')
    return {'run': run.name, 'seed': episode.get('episode_seed'), **judge_rows(episode.get('success'), rows),
            'unlock_during': unlock_during(rows, commands, top)}


def model_readings(run):
    """Step 4: the two readings, the end, and the model's usage for one run folder (see the module docstring)."""
    run = Path(run)
    loop = run/'loop'
    episode = json.loads((run/'episode.json').read_text())
    rows = [json.loads(l) for l in (loop/'steps.jsonl').read_text().splitlines() if l.strip()]
    calls = [json.loads(l) for l in (loop/'vlm.jsonl').read_text().splitlines() if l.strip()] if (loop/'vlm.jsonl').exists() else []
    ends = [json.loads(l) for l in (loop/'commands.jsonl').read_text().splitlines() if l.strip()]
    summ = json.loads((loop/'summary.json').read_text()) if (loop/'summary.json').exists() else {}
    done = json.loads((loop/'done.json').read_text())['done_time'] if (loop/'done.json').exists() else None
    success = bool(episode.get('success'))
    t_success = next((r['time'] for r in rows if r.get('arena_success')), rows[-1]['time'] if success and rows else None)
    cut = success and (done is None or t_success <= done+1e-6)
    end = summ.get('end_reason')
    if end == 'arena_ended':
        end = f"arena_{summ.get('arena_failure_reason')}"
    return {'cut': cut, 'tail': success, 'said_done': done is not None, 'done_time': done, 'success_time': t_success,
            'ended_before_done': success and done is None, 'end': end,
            'calls': len(calls), 'invalid': sum(c.get('error') is not None for c in calls),
            'codex_failures': sum(bool(c.get('codex_failure') or c.get('infra_failure')) for c in calls),
            'non_message_items': sum(len(c.get('non_message_items') or []) for c in calls),
            'commands': sum(c['kind'] == 'end' for c in ends),
            'refused': sum(c['kind'] == 'end' and c.get('status') == 'planner_refused' for c in ends),
            'input_tokens': sum(c.get('input_tokens') or 0 for c in calls),
            'output_tokens': sum(c.get('output_tokens') or 0 for c in calls),
            'model_wall_s': sum(c.get('latency_s') or 0 for c in calls)}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for b and c discordant pairs (binomial, p = 0.5); as experiment 4's."""
    n = b+c
    if n == 0:
        return 1.
    return min(1., 2*sum(math.comb(n, i) for i in range(min(b, c)+1))/2**n)


def paired(a, b):
    """Two cells over the same episodes (dicts episode -> success). Returns counts, the discordant pairs, the exact
    McNemar p and the verdict by the rule written before the run (model_cell.gap): 'a_higher' / 'b_higher' when the
    difference is above the gap in points and p is below alpha, else 'no_difference_measured' (never 'the same')."""
    keys = sorted(set(a) & set(b))
    n = len(keys)
    ka, kb = sum(bool(a[k]) for k in keys), sum(bool(b[k]) for k in keys)
    only_a = sum(bool(a[k]) and not b[k] for k in keys)
    only_b = sum(bool(b[k]) and not a[k] for k in keys)
    p = mcnemar_exact(only_a, only_b)
    gap = THRESHOLDS['model_cell']['gap']
    diff = 100*(ka-kb)/n if n else 0.
    verdict = 'no_difference_measured'
    if abs(diff) > gap['points'] and p < gap['alpha']:
        verdict = 'a_higher' if diff > 0 else 'b_higher'
    return {'n': n, 'a': ka, 'b': kb, 'only_a': only_a, 'only_b': only_b, 'diff_points': diff, 'p': p, 'verdict': verdict}


def summary(results):
    n = len(results)
    out = {'n': n}
    for key in ('arena_strict', 'legacy', 'through', 'fell', 'unlocked'):
        k = sum(r[key] for r in results)
        out[key] = {'k': k, 'wilson95': wilson(k, n)}
    out['where'] = {w: sum(r['where'] == w for r in results) for w in ('success', 'not_unlocked', 'leaf_below_60', 'fell')}
    if all('unlock_during' in r for r in results):
        kinds = sorted({r['unlock_during'] for r in results})
        out['unlock_during'] = {k: sum(r['unlock_during'] == k for r in results) for k in kinds}
    return out


if __name__ == '__main__':
    results = [judge(r) for r in sys.argv[1:]]
    for r in results:
        print(json.dumps(r))
    print(json.dumps(summary(results)))
