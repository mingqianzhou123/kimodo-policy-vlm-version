"""Experiment 3-15: Qwen3.8-27B (untrained) as the commander on SIMPLE XMovePick, turn by turn and with a streaming
harness (README.md).

Both cells are one class, ``QwenCommander``, on the model cell of experiment 3-10 (``exp10_codex.py``: the frozen
prompt with SIMPLE's facts, no object poses, the head camera image with its pose and intrinsics, depth through the
model's measure requests, the box note). What differs from 3-10's Codex cell, in both cells alike:

  - image coordinates are Qwen's own: [u, v] from 0 to 1000 over the full image (the convention this repo's Qwen
    pointing uses, ``kimodo_vla/vlm/geometry.py``: 0..1000 spans the pixel centres 0..W-1 / 0..H-1). The prompt's two
    sentences about pixels say so and the intrinsics in the camera block are given in the same units, so the
    projection formula in the prompt still holds; a measure request is turned back into pixels here.
  - the current image is enlarged ``image_scale`` times before it is sent (the cracker box is about 36 pixels wide at
    1 m in the 640 x 360 capture).

``turn`` (cell A): as 3-10, one image per call, every command executed whole.

``stream`` (cell B), the same and:
  - while a command runs, the loop (``kimodo_vla/agent/loop.py`` ``stream``) takes a capture every ``period_s`` of
    simulated time and ``watch`` asks the model, with a short prompt of its own, whether to let the command continue
    or to stop it; a stop ends the command early (the planner's ``halt``) and the next decision follows. A reply that
    is neither is counted as continue.
  - ``stream.tell_reason`` (cell B2 only): the reason the model gave for a stop is shown to it at the next decision
    (``last_command.stopped_because``) and the prompt says so; without it nothing of a look reaches the next decision
    but "interrupted".
  - every call (decision or look) shows the model the last ``frames`` captures, oldest first, with their times; the
    last one is the current image and earlier ones are sent unenlarged. The prompt says so, and its sentence
    "executed whole" is replaced by what happens now.

``check`` (no model, for the development check of the stop itself): the fixed pick script of 3-10 drives, and
``watch`` stops the commands a schedule names; a stopped step is issued again from where the robot then is.

Every model call goes to ``loop/vision.jsonl`` (decisions, as 3-10) or ``loop/watch.jsonl`` (looks, written by the
loop).
"""
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'experiment10'))
import exp10_codex  # noqa: E402  (puts experiment 5 on the path)
from exp5_vision import (KEEP, MEASURE_BUDGET, MEASURE_IN_ROW, MEASURE_MAX_PIXELS, camera_of, measure,  # noqa: E402
                         note_box, vision_template)
from kimodo_vla.agent.commander import fill  # noqa: E402
from kimodo_vla.agent.commands import CommandError, extract_json, parse, validate  # noqa: E402
from kimodo_vla.vlm.backends import LocalOpenAIBackend, png_bytes  # noqa: E402

UNITS = 1000.

# ---- the prompts: 3-10's template with these sentences replaced ---------------------------------------------
PIXELS = ("- The image is from the camera in the robot's head, 640 x 360 pixels. A pixel is [u, v]: u from 0 at the left "
          "edge to 639 at the right, v from 0 at the top to 359 at the bottom.",
          "- The image is from the camera in the robot's head. A pixel is [u, v], both numbers from 0 to 1000 over the "
          "full image: u from 0 at the left edge to 1000 at the right edge, v from 0 at the top edge to 1000 at the "
          "bottom edge.")
INTRINSICS = ('and the intrinsics fx, fy, cx, cy in pixels:', 'and the intrinsics fx, fy, cx, cy in these 0 to 1000 units:')
WHOLE = '- Everything you command is executed whole before you are asked again; the simulator is paused while you think.'
WATCHED = ('- While a command is being carried out you are shown the camera about once a second and asked, in a separate '
           'short question, whether to let it continue or to stop it. A command you stop ends early (a walk at its next '
           'moment with both feet on the ground, anything else at once); last_command then says "interrupted" and you '
           'choose the next command. The simulator is paused while you think.')
REASON = ('last_command then says "interrupted" and you', 'last_command then says "interrupted", with the reason you gave '
          '(stopped_because), and you')
FRAMES = ('- You get the last images of the camera, oldest first; "frames" in the observation gives the time (time_s) of '
          'each. The last image is the current one: the "camera" block, the pixels you name and the measurements refer '
          'to it only.')

WATCH = """You control a Unitree G1 humanoid robot in a physics simulator. A command you gave is being carried out right now.
You are shown the last images of the camera in the robot's head, oldest first ("frames" in the observation gives the time of each; the last image is now).
Decide whether the command should go on or be stopped now.

- Stop it only if going on would do harm or is pointless: the robot is about to walk into something, a hand is about to knock the object over or push it away, the object is not where the command assumed, or what the command was for is already reached.
- A command you stop ends early (a walk at its next moment with both feet on the ground, anything else at once). You are then asked for the next command, with a new image and observation.
- If nothing is wrong, let it continue. The episode is short: every stop costs time.

TASK
{task}

THE COMMAND BEING CARRIED OUT
{running}

OBSERVATION (the robot's own measured state now; no object positions are given)
{observation}

Reply with one JSON object and nothing else: {"type": "continue"} or {"type": "stop", "reason": "<a few words>"}
"""


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'not found once: {old[:50]!r}')
    return text.replace(old, new)


def turn_template(frozen):
    """3-10's model prompt (``exp10_codex``: frozen prompt + SIMPLE facts, then the vision template and SIMPLE's image
    size) with the image coordinates in Qwen's 0..1000 units."""
    out = exp10_codex.simple_size(vision_template(frozen))
    for old, new in (PIXELS, INTRINSICS):
        out = replace_once(out, old, new)
    return out


def stream_template(frozen, tell_reason=False):
    out = replace_once(turn_template(frozen), WHOLE, WATCHED)
    if tell_reason:
        out = replace_once(out, *REASON)
    return replace_once(out, PIXELS[1], PIXELS[1]+'\n'+FRAMES)


# ---- the camera in 0..1000 units ---------------------------------------------------------------------------
def camera_block(K, R, t, size):
    """The camera of a capture for the prompt: pose in the world, intrinsics in 0..1000 image units."""
    r = lambda v: [round(float(x), 4) for x in v]
    su, sv = UNITS/(size[0]-1), UNITS/(size[1]-1)
    return {'position': r(t), 'right': r(R[:, 0]), 'down': r(R[:, 1]), 'forward': r(R[:, 2]),
            'fx': round(float(K[0, 0])*su, 1), 'fy': round(float(K[1, 1])*sv, 1), 'cx': round(float(K[0, 2])*su, 1),
            'cy': round(float(K[1, 2])*sv, 1)}


def to_pixel(point, size):
    return float(point[0])/UNITS*(size[0]-1), float(point[1])/UNITS*(size[1]-1)


def check_points(value):
    points = value.get('pixels')
    if set(value)-{'type', 'pixels', 'note'}:
        raise CommandError('measure_fields', f'a measure request has only "pixels" (and "note"), got {sorted(value)}')
    if not isinstance(points, list) or not 1 <= len(points) <= MEASURE_MAX_PIXELS:
        raise CommandError('measure_pixels', f'"pixels" must be a list of 1 to {MEASURE_MAX_PIXELS} [u, v] pairs')
    out = []
    for p in points:
        if (not isinstance(p, (list, tuple)) or len(p) != 2 or not all(isinstance(x, (int, float)) for x in p)
                or not all(np.isfinite(p))):
            raise CommandError('measure_pixels', f'each pixel is [u, v] with two numbers, got {p!r}')
        if not all(0 <= float(x) <= UNITS for x in p):
            raise CommandError('measure_pixels', f'pixel {list(p)} is outside the image (0 to 1000)')
        out.append((float(p[0]), float(p[1])))
    return out


# ---- the model behind the local endpoint, with more than one image -----------------------------------------
class FramesBackend(LocalOpenAIBackend):
    """The local endpoint (``qwen_serve.py``, or vLLM) asked with several images: ``ask(images, prompt, max_tokens)``,
    the images oldest first. The last one is enlarged ``image_scale`` times (config, default 1); ``max_tokens`` is the
    reply's limit for this call and ``think`` whether the model thinks before answering (the thinking counts toward
    the limit)."""

    def __init__(self, config, post=None):
        super().__init__(config, post)
        self.scale = int(config.get('image_scale', 1))
        self.earlier, self.limit, self.think = [], None, False

    def request(self, prompt, image_b64):
        url, headers, body = super().request(prompt, image_b64)
        content = body['messages'][0]['content']
        body['messages'][0]['content'] = self.earlier+content
        if self.limit:
            body['max_tokens'] = int(self.limit)
        body['chat_template_kwargs'] = {'enable_thinking': bool(self.think)}
        return url, headers, body

    def read(self, response):
        # qwen_serve.py answers without the thinking (and its length as reasoning_chars); vLLM leaves it in the text
        # (or, with a reasoning parser, in reasoning_content): the answer is what follows the last </think>, and a
        # reply cut off inside its thinking is an empty answer.
        out = super().read(response)
        text, message = out['text'], response['choices'][0]['message']
        reasoning = response.get('reasoning_chars') or len(message.get('reasoning_content') or '')
        if '</think>' in text:
            thought, text = text.rsplit('</think>', 1)
            reasoning += len(thought)
        elif '<think>' in text:
            reasoning, text = reasoning+len(text), ''
        return {**out, 'text': text.strip(), 'reasoning_chars': reasoning}

    def ask(self, images, prompt, max_tokens, think=False):
        from PIL import Image
        part = lambda image: {'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,'+base64.b64encode(png_bytes(image)).decode()}}
        last = images[-1]
        if self.scale > 1:
            last = last.resize((last.width*self.scale, last.height*self.scale), Image.BICUBIC)
        self.earlier, self.limit, self.think = [part(image) for image in images[:-1]], max_tokens, think
        try:
            return {**self.generate(last, prompt, max_tokens), 'images': len(images)}
        finally:
            self.earlier, self.limit, self.think = [], None, False


# ---- the commander -----------------------------------------------------------------------------------------
class QwenCommander:
    """See the module text. ``frames`` 1 and no ``watch_template``: turn by turn; otherwise the streaming cell."""
    needs_image = True

    def __init__(self, backend, limits, template, watch_template=None, max_tokens=400, watch_tokens=40, frames=1,
                 think=False):
        self.backend, self.limits, self.template, self.watch_template = backend, limits, template, watch_template
        self.think = bool(think)        # decisions only; a look never thinks (it has to be short)
        self.max_tokens, self.watch_tokens, self.frames = int(max_tokens), int(watch_tokens), int(frames)
        self.measurements, self.measures_used, self.in_row, self.model_calls = [], 0, 0, 0
        self.box = None
        self.loop = None

    def bind(self, loop):
        self.loop = loop

    # ---- what the model gets --------------------------------------------------------------------------
    def capture(self, observation):
        """The capture of this instant: the newest file in loop/, checked against the observation's time."""
        files = sorted((self.loop.run/'loop').glob('capture-*.npz'))
        if not files:
            raise RuntimeError('no capture for this call')
        data = np.load(files[-1])
        if abs(float(data['time'])-(self.loop.start_time+observation['time_s'])) > 1e-3:
            raise RuntimeError(f'the newest capture ({files[-1].name}) is not of this instant')
        return files[-1], data

    def images(self, image):
        """(images oldest first with the current one last, their times for the observation or None)."""
        if self.frames == 1:
            return [image], None
        from PIL import Image
        recent = list(self.loop.frames)[-self.frames:]      # the loop's last captures; the newest is this instant's
        shown = [Image.fromarray(np.asarray(np.load(f['path'])['rgb'], dtype=np.uint8)) for f in recent[:-1]]+[image]
        times = [f['time'] for f in recent]
        return shown, [{'image': i+1, 'time_s': round(float(t-self.loop.start_time), 2)} for i, t in enumerate(times)]

    def shown(self, observation, camera, frames):
        out = {k: v for k, v in observation.items() if k != 'objects'}
        out['budget'] = {**observation.get('budget', {}), 'measures_left': MEASURE_BUDGET-self.measures_used}
        if frames is not None:
            out['frames'] = frames
        out['camera'] = camera
        out['measurements'] = self.measurements[-KEEP:]
        return out

    def log(self, row):
        with (self.loop.run/'loop'/'vision.jsonl').open('a') as f:
            f.write(json.dumps(row, default=str)+'\n')

    # ---- one decision -----------------------------------------------------------------------------------
    def next(self, observation, image=None, error=None):
        path, data = self.capture(observation)
        K, R, t = camera_of(data)
        depth = np.asarray(data['depth'], dtype=float)
        size = (depth.shape[1], depth.shape[0])
        camera = camera_block(K, R, t, size)
        images, frames = self.images(image)
        measured = 0
        while True:
            prompt = fill(self.template, self.shown(observation, camera, frames), error)
            begin = time.perf_counter()
            reply = self.backend.ask(images, prompt, self.max_tokens, self.think)
            call = self.model_calls
            self.model_calls += 1
            raw = reply.get('text', '')
            box = note_box(raw)
            if box is not None:
                self.box = box
            record = {'source': getattr(self.backend, 'name', 'vlm'), 'raw': raw, 'command': None, 'error': None,
                      **{k: v for k, v in reply.items() if k not in ('text', 'prompt', 'response')}}
            record['prompt_chars'] = len(prompt)
            row = {'model_call': call, 'time_s': observation['time_s'], 'capture': path.name, 'raw': raw, 'note_box': box,
                   'images': len(images), 'latency_s': reply.get('latency_s'), 'input_tokens': reply.get('input_tokens'),
                   'output_tokens': reply.get('output_tokens'), 'reasoning_chars': reply.get('reasoning_chars'),
                   'infra_failure': reply.get('infra_failure'),
                   'error_summary': reply.get('error_summary'), 'wall_s': time.perf_counter()-begin}
            vision = {'model_call': call, 'measured_before': measured, 'note_box': box}
            if reply.get('infra_failure'):
                self.log({**row, 'kind': 'infra_failure'})
                return {**record, 'vision': vision}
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
                    points = check_points(value)
                except CommandError as exc:
                    self.log({**row, 'kind': 'measure_refused', 'error': str(exc)})
                    self.in_row = 0
                    return {**record, 'error': str(exc), 'vision': {**vision, 'measure_refused': True}}
                results = []
                for u, v in points:
                    m = measure(depth, K, R, t, *to_pixel((u, v), size))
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
            self.log({**row, 'kind': 'command' if record['error'] is None else 'invalid', 'error': record['error'],
                      'command': record['command']})
            return {**record, 'vision': vision}

    # ---- one look while a command runs ------------------------------------------------------------------
    def watch(self, observation, image, running):
        images, frames = self.images(image)
        shown = {'task': observation.get('task', ''), 'time_s': observation['time_s'], 'robot': observation['robot'],
                 'frames': frames, 'measurements': self.measurements[-KEEP:], 'your_last_box_estimate': self.box}
        told = {'command': running['command'], 'running_s': round(float(running['running_s']), 2),
                'planned_left_s': round(float(running['planned_left_s']), 2)}
        prompt = fill(self.watch_template.replace('{running}', json.dumps(told, separators=(', ', ': '))), shown)
        reply = self.backend.ask(images, prompt, self.watch_tokens)
        raw = reply.get('text', '')
        try:
            value = extract_json(raw)
        except CommandError:
            value = None
        kind = value.get('type') if isinstance(value, dict) else None
        return {'raw': raw, 'stop': kind == 'stop', 'valid': kind in ('continue', 'stop'),
                'reason': str(value.get('reason'))[:200] if kind == 'stop' and value.get('reason') else None,
                'images': len(images), 'prompt_chars': len(prompt), 'latency_s': reply.get('latency_s'),
                'input_tokens': reply.get('input_tokens'), 'output_tokens': reply.get('output_tokens'),
                'infra_failure': reply.get('infra_failure')}


class StreamCheck:
    """No model: the fixed script drives and ``watch`` stops what ``stops`` names ([type, k, n]: the n-th look, from 1,
    of the k-th command of that type). The step of a stopped command is issued again, from where the robot then is.
    ``prelude``: commands issued first, each once whether stopped or not (walks and turns long enough to be stopped in
    the middle of a step, which the pick's own short walk is not); after them the robot is turned back to the heading
    it started with (the script's grasp assumes it), then the script takes over."""
    needs_image = False

    def __init__(self, reference, stops, prelude=()):
        self.reference, self.stops = reference, {(str(kind), int(k), int(n)) for kind, k, n in stops}
        self.prelude, self.scripted, self.heading = list(prelude), False, None
        self.looks, self.order, self.counts = {}, {}, {}

    def next(self, observation, image=None, error=None):
        if self.heading is None:
            self.heading = observation['robot']['heading_deg']
        if self.prelude:
            command = validate(self.prelude.pop(0), None, observation['robot']['pelvis'])
            return {'source': 'prelude', 'raw': None, 'command': command, 'error': None}
        off = (self.heading-observation['robot']['heading_deg']+180) % 360-180
        if not self.scripted and abs(off) >= 2:       # the stopped turns left the robot turned: face as at the start
            return {'source': 'prelude', 'raw': None, 'command': {'type': 'turn', 'left_deg': round(off, 1)}, 'error': None}
        last = observation.get('last_command') or {}
        if self.scripted and last.get('status') == 'interrupted':
            self.reference.script.index -= 1
        self.scripted = True
        return self.reference.next(observation, image, error)

    def watch(self, observation, image, running):
        index, kind = running['index'], running['command']['type']
        if index not in self.order:
            self.order[index] = self.counts[kind] = self.counts.get(kind, 0)+1
        n = self.looks[index] = self.looks.get(index, 0)+1
        stop = (kind, self.order[index], n) in self.stops
        return {'raw': None, 'stop': stop, 'valid': True, 'reason': 'scheduled' if stop else None}


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' whose file is this one. ``arm``: 'turn', 'stream'
    (both: ``model`` = the endpoint, the top-level entry of that name in the configuration) or 'check' (no model:
    ``reference`` = the fixed script's entry, ``stops``)."""
    if task != 'simple_xmove_pick':
        raise ValueError(f'built for simple_xmove_pick, not {task}')
    commanders = config['commanders']
    if spec['arm'] == 'check':
        return StreamCheck(make(commanders[spec['reference']]), spec.get('stops', []), spec.get('prelude', []))
    frozen = exp10_codex.frozen_prompt(config)
    # the limits the prompt states (3-10's model cell: a walk up to 1.9 m, the pelvis up to 0.79 m)
    limits = {**config.get('limits', {}), **commanders['codex_gpt'].get('limits', {})}
    backend = FramesBackend(config[spec['model']])
    tokens, think = int(spec.get('max_tokens', 400)), bool(spec.get('think'))
    if spec['arm'] == 'turn':
        return QwenCommander(backend, limits, turn_template(frozen), max_tokens=tokens, think=think)
    if spec['arm'] == 'stream':
        return QwenCommander(backend, limits, stream_template(frozen, bool(spec['stream'].get('tell_reason'))), WATCH,
                             tokens, int(spec.get('watch_tokens', 40)),
                             int(spec['stream'].get('frames', 3)), think)
    raise ValueError(spec['arm'])


PROMPT_FILES = {'qwen-turn-prompt.txt': ('the decision prompt of cell A (qwen_turn)', turn_template),
                'qwen-stream-prompt.txt': ('the decision prompt of cell B (qwen_stream)', stream_template),
                'qwen-stream-reason-prompt.txt': ('the decision prompt of cell B2 (qwen_stream_reason)',
                                                  lambda frozen: stream_template(frozen, True)),
                'watch-prompt.txt': ('the prompt of a look while a command runs (cell B)', lambda frozen: WATCH)}


def prompt_file(name, config):
    about, build = PROMPT_FILES[name]
    return (f'# Experiment 3-15, {about}: generated by stream_qwen.py (python stream_qwen.py writes these files;\n'
            f'# test_exp15.py checks they match). {{task}} is SIMPLE\'s own instruction, verbatim.\n\n'
            + build(exp10_codex.frozen_prompt(config)))


if __name__ == '__main__':
    from kimodo_vla.agent.commander import load_config
    loaded = load_config(HERE/'exp15_harness.json')
    for file in PROMPT_FILES:
        (HERE/file).write_text(prompt_file(file, loaded))
        print('wrote', HERE/file)
