"""Experiment 5, the "see the positions yourself" cell (README "加一组：自己看位置").

``VisionCommander`` is full control (as step 0, ``codex_gpt``) with every object pose taken out of what the model gets:
the observation keeps the robot's own state, the last command's result and the budgets, and adds the head camera's
pose and intrinsics at the moment of the image (``camera``) and the results of the model's own depth measurements
(``measurements``). A reply ``{"type": "measure", "pixels": [[u, v], ...]}`` is caught here before the frozen command
check: each pixel's depth (median of the valid depths in a 5 x 5 window) and the camera pose give a world point; the
model is then asked again. Measurements have their own budget (30 replies per episode, at most 3 in a row, at most 8
pixels each) and do not count toward the 60 calls or the 40 commands; a measure reply beyond those limits, or a malformed
one, is an invalid reply like any other. Every reply may carry ``"note": {"box": [x, y, z]}`` (the frozen check accepts
``note`` and drops it): logged only. Every model call goes to ``loop/vision.jsonl``.

The camera pose is the one the simulator side computes from the robot's measured body pose (``camera_*_live`` in the
capture, agentic/arena/command_loop.py ``vision_extras``), never the camera's own reported pose (it stays at spawn).

``VisionCheck`` is the development check without a model: the reference script drives the robot and, at every capture,
the box's true centre and the target board's centre are projected with that camera pose, measured at the projected
pixel and compared (the truth is used only to check the conversion); it also builds the prompt the model would get and
lists every object-truth number that appears in it (``loop/vision_check.jsonl``).
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commander import fill
from kimodo_vla.agent.commands import CommandError, extract_json, parse

MEASURE_MAX_PIXELS = 8
MEASURE_IN_ROW = 3
MEASURE_BUDGET = 30
WINDOW = 5
KEEP = 8
MAX_DEPTH_M = 20.
WIDTH, HEIGHT = 640, 480

CAMERA_SECTION = """THE CAMERA
- The image is from the camera in the robot's head, 640 x 480 pixels. A pixel is [u, v]: u from 0 at the left edge to 639 at the right, v from 0 at the top to 479 at the bottom.
- The observation's "camera" gives, at the moment of the image: the camera's position in the world frame, the world directions of the image's right (+u), down (+v) and forward (viewing) axes, and the intrinsics fx, fy, cx, cy in pixels: a point at distance d along the forward axis, x along the right axis and y along the down axis appears at u = cx + fx*x/d, v = cy + fy*y/d.
- No positions of objects are given. To find where something is, reply with a measure request (below) naming up to 8 pixels of the current image. The camera's depth gives the distance at each of them and the system turns it into a world point, from the depth and the camera's pose only. The results appear in the next observation under "measurements" (the most recent 8), each with the time (time_s) and the model call (call) it was measured at; a pixel with no depth gives null. A measurement is where that surface was at that moment: after the box or the hands have moved, older measurements of them are no longer valid.
- A measure request is not a body command and does not count toward the commands. At most 3 can come in a row (the 4th reply must be a body command) and at most 30 in the episode (budget.measures_left).

"""

MEASURE_LINE = ('{"type": "measure", "pixels": [[u, v], ...]}                        '
                'not a body command: measure up to 8 pixels of the current image (see THE CAMERA)\n')

NOTE_SECTION = ('With every reply, add your current estimate of the box\'s centre in the world frame: "note": {"box": [x, y, z]}, '
                'or "note": {"box": null} if you do not know it. It is only recorded and changes nothing.\n\n')

OBSERVATION_OLD = 'OBSERVATION (ground truth from the simulator)'
OBSERVATION_NEW = 'OBSERVATION (the robot\'s own measured state; no object positions are given)'


def vision_template(frozen):
    """The frozen step-0 prompt with only these changes: the camera section before COMMANDS, the measure request after
    the done line, the note request before TASK, the observation heading."""
    out = frozen
    for old, new in ((OBSERVATION_OLD, OBSERVATION_NEW),
                     ('COMMANDS (reply with exactly one', CAMERA_SECTION+'COMMANDS (reply with exactly one'),
                     ('\nTASK\n', '\n'+NOTE_SECTION+'TASK\n')):
        if out.count(old) != 1:
            raise ValueError(f'the frozen prompt changed: {old!r} not found once')
        out = out.replace(old, new)
    lines = out.split('\n')
    done = [i for i, line in enumerate(lines) if line.startswith('{"type": "done"}')]
    if len(done) != 1:
        raise ValueError('the frozen prompt changed: no single done line')
    lines.insert(done[0]+1, MEASURE_LINE.rstrip('\n'))
    return '\n'.join(lines)


# ---- camera geometry -------------------------------------------------------------------------------------
def camera_of(capture):
    """(K, R, t): intrinsics, camera-to-world rotation (columns: right, down, forward) and position, from a capture made
    with COMMAND_VISION."""
    if 'camera_rotation_live' not in capture.files:
        raise ValueError('the capture has no live camera pose (COMMAND_VISION was not set)')
    return (np.asarray(capture['K'], dtype=float).reshape(3, 3), np.asarray(capture['camera_rotation_live'], dtype=float),
            np.asarray(capture['camera_position_live'], dtype=float).reshape(3))


def camera_block(K, R, t):
    r = lambda v: [round(float(x), 4) for x in v]
    return {'position': r(t), 'right': r(R[:, 0]), 'down': r(R[:, 1]), 'forward': r(R[:, 2]),
            'fx': round(float(K[0, 0]), 2), 'fy': round(float(K[1, 1]), 2), 'cx': round(float(K[0, 2]), 2),
            'cy': round(float(K[1, 2]), 2), 'image_size': [WIDTH, HEIGHT]}


def measure(depth, K, R, t, u, v, window=WINDOW):
    """World point at pixel (u, v): median of the valid depths (finite, > 0, < 20 m) in a window around it, along the
    ray through (u, v). None when there is none."""
    h, w = depth.shape
    iu, iv, half = int(round(u)), int(round(v)), window//2
    patch = depth[max(0, iv-half):min(h, iv+half+1), max(0, iu-half):min(w, iu+half+1)]
    valid = patch[np.isfinite(patch) & (patch > 0) & (patch < MAX_DEPTH_M)]
    if valid.size == 0:
        return None
    d = float(np.median(valid))
    ray = np.linalg.solve(K, np.array([u, v, 1.]))
    return R @ (d*ray) + t, d


def project(point, K, R, t):
    """Pixel (u, v) and depth along the forward axis of a world point."""
    c = R.T @ (np.asarray(point, dtype=float)-t)
    if c[2] <= 1e-6:
        return None, None, float(c[2])
    p = K @ (c/c[2])
    return float(p[0]), float(p[1]), float(c[2])


def note_box(raw):
    try:
        value = extract_json(raw)
    except CommandError:
        return None
    note = value.get('note')
    box = note.get('box') if isinstance(note, dict) else None
    if isinstance(box, (list, tuple)) and len(box) == 3 and all(isinstance(x, (int, float)) for x in box):
        return [float(x) for x in box]
    return None


def check_pixels(value):
    pixels = value.get('pixels')
    if set(value) - {'type', 'pixels', 'note'}:
        raise CommandError('measure_fields', f'a measure request has only "pixels" (and "note"), got {sorted(value)}')
    if not isinstance(pixels, list) or not 1 <= len(pixels) <= MEASURE_MAX_PIXELS:
        raise CommandError('measure_pixels', f'"pixels" must be a list of 1 to {MEASURE_MAX_PIXELS} [u, v] pairs')
    out = []
    for p in pixels:
        if (not isinstance(p, (list, tuple)) or len(p) != 2 or not all(isinstance(x, (int, float)) for x in p)
                or not all(np.isfinite(p))):
            raise CommandError('measure_pixels', f'each pixel is [u, v] with two numbers, got {p!r}')
        u, v = float(p[0]), float(p[1])
        if not (0 <= u <= WIDTH-1 and 0 <= v <= HEIGHT-1):
            raise CommandError('measure_pixels', f'pixel {[u, v]} is outside the {WIDTH} x {HEIGHT} image')
        out.append((u, v))
    return out


class VisionCommander:
    """Full control without object poses; see the module docstring. ``backend``, ``limits`` and ``max_tokens`` are those
    of ``codex_gpt``; ``frozen`` is its (frozen) prompt template, changed by ``vision_template``."""
    needs_image = True

    def __init__(self, backend, limits, frozen, board_sentence, max_tokens=256):
        self.backend, self.limits, self.max_tokens = backend, limits, int(max_tokens)
        self.template = vision_template(frozen)
        self.board_sentence = board_sentence
        self.measurements, self.measures_used, self.in_row, self.model_calls = [], 0, 0, 0
        self.loop = None

    def bind(self, loop):
        self.loop = loop

    # ---- what the model gets --------------------------------------------------------------------------
    def capture(self, observation):
        """The capture of this decision: the newest file in loop/, checked against the observation's time."""
        files = sorted((self.loop.run/'loop').glob('capture-*.npz'))
        if not files:
            raise RuntimeError('no capture for this decision')
        data = np.load(files[-1])
        if abs(float(data['time'])-(self.loop.start_time+observation['time_s'])) > 1e-3:
            raise RuntimeError(f'the newest capture ({files[-1].name}) is not of this decision')
        return files[-1], data

    def shown(self, observation, camera):
        out = {k: v for k, v in observation.items() if k != 'objects'}
        out['task'] = f"{observation.get('task', '')}\n{self.board_sentence}" if self.board_sentence else observation.get('task', '')
        out['budget'] = {**observation.get('budget', {}), 'measures_left': MEASURE_BUDGET-self.measures_used}
        out['camera'] = camera
        out['measurements'] = self.measurements[-KEEP:]
        return out

    def log(self, row):
        if self.loop is not None:
            with (self.loop.run/'loop'/'vision.jsonl').open('a') as f:
                f.write(json.dumps(row, default=str)+'\n')

    # ---- one decision -----------------------------------------------------------------------------------
    def next(self, observation, image=None, error=None):
        path, data = self.capture(observation)
        K, R, t = camera_of(data)
        depth = np.asarray(data['depth'], dtype=float) if 'depth' in data.files else None
        camera = camera_block(K, R, t)
        measured = 0
        while True:
            shown = self.shown(observation, camera)
            prompt = fill(self.template, shown, error)
            begin = time.perf_counter()
            reply = self.backend.generate(image, prompt, self.max_tokens)
            call = self.model_calls
            self.model_calls += 1
            raw = reply.get('text', '')
            record = {'source': getattr(self.backend, 'name', 'vlm'), 'raw': raw, 'command': None, 'error': None,
                      **{k: v for k, v in reply.items() if k not in ('text', 'prompt', 'response')}}
            record['prompt_chars'] = len(prompt)
            row = {'model_call': call, 'time_s': observation['time_s'], 'capture': path.name, 'raw': raw,
                   'note_box': note_box(raw), 'latency_s': reply.get('latency_s'), 'input_tokens': reply.get('input_tokens'),
                   'output_tokens': reply.get('output_tokens'), 'infra_failure': reply.get('infra_failure'),
                   'error_summary': reply.get('error_summary'), 'wall_s': time.perf_counter()-begin}
            if reply.get('infra_failure'):
                self.log({**row, 'kind': 'infra_failure'})
                record['vision'] = {'model_call': call, 'measured_before': measured, 'note_box': row['note_box']}
                return record
            try:
                value = extract_json(raw)
            except CommandError:
                value = None
            if isinstance(value, dict) and value.get('type') == 'measure':
                try:
                    if self.in_row >= MEASURE_IN_ROW:
                        raise CommandError('measure_limit', f'{MEASURE_IN_ROW} measure requests in a row: this reply must be a body command')
                    if self.measures_used >= MEASURE_BUDGET:
                        raise CommandError('measure_limit', f'the {MEASURE_BUDGET} measure requests of this episode are used up')
                    pixels = check_pixels(value)
                except CommandError as exc:
                    record['error'] = str(exc)
                    record['vision'] = {'model_call': call, 'measured_before': measured, 'note_box': row['note_box'],
                                        'measure_refused': True}
                    self.log({**row, 'kind': 'measure_refused', 'error': str(exc)})
                    self.in_row = 0
                    return record
                results = []
                for u, v in pixels:
                    m = measure(depth, K, R, t, u, v) if depth is not None else None
                    results.append({'pixel': [round(u, 1), round(v, 1)], 'time_s': round(float(observation['time_s']), 2),
                                    'call': call, 'point': None if m is None else [round(float(x), 3) for x in m[0]],
                                    'depth_m': None if m is None else round(m[1], 3)})
                self.measurements.extend(results)
                self.measures_used += 1
                self.in_row += 1
                measured += 1
                self.log({**row, 'kind': 'measure', 'results': results, 'measures_used': self.measures_used})
                error = None
                continue
            self.in_row = 0
            try:
                record['command'] = parse(raw, self.limits, observation['robot']['pelvis'])
            except CommandError as exc:
                record['error'] = str(exc)
            record['vision'] = {'model_call': call, 'measured_before': measured, 'note_box': row['note_box']}
            self.log({**row, 'kind': 'command' if record['error'] is None else 'invalid', 'error': record['error'],
                      'command': record['command']})
            return record


# ---- the development check (no model) -------------------------------------------------------------------
def truth_numbers(objects):
    """Every number in the object truth with magnitude >= 0.05 (smaller ones, e.g. quaternion parts near 0, would match
    too much by chance)."""
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) >= .05:
            out.add(float(x))
    walk(objects)
    return out


NUMBER = re.compile(r'(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


def leaks(prompt, objects, tol=1e-3):
    """Numbers printed in the prompt that lie within ``tol`` (1 mm) of an object-truth number, with a little context.
    A hit is not proof of a leak (a robot number can be that close by chance); every hit is looked at."""
    truth = np.array(sorted(truth_numbers(objects)))
    hits = []
    if truth.size == 0:
        return hits
    for m in NUMBER.finditer(prompt):
        x = float(m.group())
        if abs(x) < .05:
            continue
        near = truth[np.abs(truth-x) <= tol]
        if near.size:
            hits.append({'printed': m.group(), 'truth': float(near[0]),
                         'context': prompt[max(0, m.start()-60):m.end()+20]})
    return hits


def moved_objects(objects, shift=.37, turn=.21):
    """A copy of the object truth with every number changed (added ``shift``, quaternion parts ``turn``)."""
    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return x+shift
        return x+'(moved)' if isinstance(x, str) else x
    return [walk(o) for o in objects]


def obj(observation, name):
    return next((o for o in observation.get('objects', []) if o['name'] == name), None)


class VisionCheck(VisionCommander):
    """The reference script drives; at each capture the truth is projected and measured (see the module docstring)."""

    def __init__(self, limits, frozen, reference, board_sentence):
        super().__init__(None, limits, frozen, board_sentence)
        self.reference = reference

    def next(self, observation, image=None, error=None):
        path, data = self.capture(observation)
        K, R, t = camera_of(data)
        depth = np.asarray(data['depth'], dtype=float) if 'depth' in data.files else None
        row = {'time_s': observation['time_s'], 'capture': path.name, 'has_depth': depth is not None,
               'camera': camera_block(K, R, t),
               'reported_camera_position': np.asarray(data['camera_position'], dtype=float).ravel().round(4).tolist(),
               'hands': observation['robot'].get('hands')}
        box, board = obj(observation, 'box'), obj(observation, 'shelf_target_layer')
        for name, entity, point in (('box', box, None if box is None else box['position']),
                                    ('target_board', board, None if board is None else
                                     (board.get('oriented') or board)['center'][:2]+[board['max'][2]])):
            if point is None:
                continue
            u, v, z = project(point, K, R, t)
            entry = {'truth_point': [round(float(x), 4) for x in point], 'forward_m': round(z, 3)}
            inside = u is not None and 0 <= u <= WIDTH-1 and 0 <= v <= HEIGHT-1
            entry['in_frame'] = bool(inside)
            if inside:
                entry['pixel'] = [round(u, 1), round(v, 1)]
                if depth is not None:
                    m = measure(depth, K, R, t, u, v)
                    if m is not None:
                        p, d = m
                        entry.update(measured=[round(float(x), 4) for x in p], measured_depth=round(d, 4))
                        if name == 'box':
                            entry['to_surface_m'] = round(box_surface_distance(p, box), 4)
                            entry['visible'] = bool(z-.16 <= d <= z+.01)   # the front face, not something in front
                        else:
                            entry['to_board_top_m'] = round(float(p[2]-point[2]), 4)
                            entry['visible'] = bool(abs(d-z) < .3)
            row[name] = entry
        shelf = obj(observation, 'shelf')
        if shelf is not None:
            corners = [[x, y, z] for x in (shelf['min'][0], shelf['max'][0]) for y in (shelf['min'][1], shelf['max'][1])
                       for z in (shelf['min'][2], shelf['max'][2])]
            seen = [project(c, K, R, t) for c in corners]
            row['shelf_corners_in_frame'] = sum(1 for u, v, z in seen if u is not None and 0 <= u <= WIDTH-1 and 0 <= v <= HEIGHT-1)
        shown = self.shown(observation, camera_block(K, R, t))
        prompt = fill(self.template, shown, None)
        row['leaks'] = leaks(prompt, observation.get('objects', []))
        # the decisive check: the same decision with every object moved (and turned) gives the same text, byte for byte
        moved = {**observation, 'objects': moved_objects(observation.get('objects', []))}
        row['prompt_independent_of_objects'] = fill(self.template, self.shown(moved, camera_block(K, R, t)), None) == prompt
        if not (self.loop.run/'loop'/'vision_prompt_example.txt').exists():
            (self.loop.run/'loop'/'vision_prompt_example.txt').write_text(prompt)
        record = self.reference.next(observation, image, error)
        row['reference_command'] = (record.get('command') or {}).get('type')
        with (self.loop.run/'loop'/'vision_check.jsonl').open('a') as f:
            f.write(json.dumps(row, default=str)+'\n')
        return record


def box_surface_distance(p, box):
    """Distance from a point to the surface of the box (oriented cuboid; 0 on the surface)."""
    from kimodo_vla.oracle.geometry import rotation_wxyz
    R = rotation_wxyz(box['quat_wxyz'])
    local = R.T @ (np.asarray(p, dtype=float)-np.asarray(box['position'], dtype=float))
    half = np.asarray(box['size'], dtype=float)/2
    q = np.abs(local)-half
    outside = np.linalg.norm(np.maximum(q, 0))
    inside = min(float(np.max(q)), 0.)
    return float(outside+abs(inside)) if outside > 0 else float(abs(inside))


def make_vision_commander(spec, config, make):
    """``vlm`` names the model's commander (``codex_gpt``): its prompt page, limits and, for the cell, its backend.
    The check builds no backend (no model is called)."""
    from kimodo_vla.agent.commander import load_prompt
    commanders = config['commanders']
    vspec = commanders[spec['vlm']]
    frozen = load_prompt(Path(vspec['_dir'])/vspec['page'])
    limits = {**config.get('limits', {}), **vspec.get('limits', {})}
    sentence = spec.get('board_sentence') or ''
    if spec['arm'] == 'vision_check':
        return VisionCheck(limits, frozen, make(commanders[spec['reference']]), sentence)
    if not sentence:
        raise ValueError('the vision cell needs its board_sentence (README: fixed on a development image)')
    vlm = make(vspec)
    return VisionCommander(vlm.backend, vlm.limits, frozen, sentence, vlm.max_tokens)
