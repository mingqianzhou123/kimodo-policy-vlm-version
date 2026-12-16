"""Offline checks of experiment 3-15 (no simulator, no model)."""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]/'pilot_experiments2'/'experiment3'))

import stream_qwen  # noqa: E402
from stream_qwen import FramesBackend, QwenCommander, StreamCheck, camera_block, to_pixel  # noqa: E402
from test_exp3_loop import FK, ListCommander, StandInPlanner, drive, sample, standing  # noqa: E402
from kimodo_vla.agent.commander import load_config  # noqa: E402
from kimodo_vla.agent.episode_log import read_jsonl  # noqa: E402
from kimodo_vla.agent.kinematic import KinematicPlanner, feet_height  # noqa: E402
from kimodo_vla.agent.loop import CommandLoopPolicy  # noqa: E402
from kimodo_vla.agent.planner import hold_rows  # noqa: E402
from kimodo_vla.core.types import G1_JOINT_NAMES  # noqa: E402

CONFIG = load_config(HERE/'exp15_harness.json')


# ---- the prompts -------------------------------------------------------------------------------------------
def test_prompt_files_match_and_differ_only_where_said():
    for name in stream_qwen.PROMPT_FILES:
        assert (HERE/name).read_text() == stream_qwen.prompt_file(name, CONFIG), name
    frozen = stream_qwen.exp10_codex.frozen_prompt(CONFIG)
    codex = (HERE.parent/'experiment10'/'codex-prompt.txt').read_text()
    codex = codex[codex.index('\n\n')+2:]
    turn, stream = stream_qwen.turn_template(frozen), stream_qwen.stream_template(frozen)
    back = turn.replace(stream_qwen.PIXELS[1], stream_qwen.PIXELS[0]).replace(stream_qwen.INTRINSICS[1], stream_qwen.INTRINSICS[0])
    assert back == codex                               # cell A = 3-10's prompt with the two coordinate sentences
    assert stream.replace(stream_qwen.WATCHED, stream_qwen.WHOLE).replace('\n'+stream_qwen.FRAMES, '') == turn
    assert 'pixels' not in stream_qwen.PIXELS[1].split('A pixel')[0] and '639' not in turn and '359' not in turn
    for key in ('{task}', '{running}', '{observation}'):
        assert stream_qwen.WATCH.count(key) == 1


def test_configuration_builds_every_arm(monkeypatch):
    commanders = CONFIG['commanders']
    assert commanders['qwen_stream']['stream'] == {'period_s': 1.0, 'max_checks': 60, 'frames': 3}      # as run
    assert 'stream' not in commanders['qwen_turn']
    same = lambda spec: {k: v for k, v in spec.items() if k not in ('arm', 'stream', 'watch_tokens', '_about')}
    assert same(commanders['qwen_turn']) == same(commanders['qwen_stream'])     # one model, one endpoint, one planner
    turn = stream_qwen.make_commander(commanders['qwen_turn'], CONFIG, None, 'simple_xmove_pick')
    stream = stream_qwen.make_commander(commanders['qwen_stream'], CONFIG, None, 'simple_xmove_pick')
    assert same(commanders['qwen_turn_think']) == same(commanders['qwen_stream_think'])
    thinking = stream_qwen.make_commander(commanders['qwen_stream_think'], CONFIG, None, 'simple_xmove_pick')
    assert (thinking.think, thinking.max_tokens, thinking.watch_tokens, turn.think) == (True, 4096, 40, False)
    assert (turn.frames, turn.watch_template) == (1, None) and (stream.frames, stream.watch_tokens) == (3, 40)
    assert turn.limits['walk_max_m'] == 1.9 and turn.backend.scale == 2 and turn.backend is not stream.backend
    with pytest.raises(ValueError):
        stream_qwen.make_commander(commanders['qwen_turn'], CONFIG, None, 'simple_carry')


# ---- the loop: looks while a command runs --------------------------------------------------------------------
class LongPlanner(StandInPlanner):
    """Each command lasts ``chunks`` chunks of 25 rows (0.5 s each); ``halt`` keeps ``keep`` rows of what is left."""

    def __init__(self, chunks=6, keep=0):
        self.chunks, self.keep, self.halts = chunks, keep, []

    def start(self, command, context):
        info = super().start(command, context)
        self.left = self.chunks
        return info

    def chunk(self, request):
        if self.left == 0:
            return None
        self.left -= 1
        obs = request['observation']['oracle_history'][-1]
        return hold_rows(obs, np.eye(3), 25, self.hands)

    def pending(self):
        return self.left*25

    def halt(self, obs):
        self.halts.append(obs['time'])
        self.left = 1 if self.keep else 0
        return {'how': 'cut', 'rows_left': self.left*25}


class Watcher(ListCommander):
    """Stops the command when the look number is in ``stop_at`` (looks counted over the episode, from 0)."""

    def __init__(self, replies, stop_at=(), needs_image=True):
        super().__init__(replies, needs_image)
        self.stop_at, self.looks = set(stop_at), []

    def watch(self, observation, image, running):
        self.looks.append((observation['time_s'], running))
        stop = len(self.looks)-1 in self.stop_at
        return {'raw': 'x', 'stop': stop, 'valid': True, 'reason': 'test' if stop else None}


def stream_policy(tmp_path, commander, planner, monkeypatch, **stream):
    monkeypatch.setattr(CommandLoopPolicy, 'image', lambda self, vision: 'image' if vision else None)
    config = {'budgets': {'start_hold_s': 0.}, 'stream': {'period_s': 1., **stream}}
    return CommandLoopPolicy(None, None, tmp_path, config=config, task_text='t', planner=planner, commander=commander)


def test_looks_come_once_a_second_and_change_nothing_when_they_say_continue(tmp_path, monkeypatch):
    commander = Watcher([{'type': 'walk', 'forward_m': .5}, {'type': 'hand', 'left': 'close'}])
    policy = stream_policy(tmp_path/'s', commander, LongPlanner(chunks=6), monkeypatch)
    responses = drive(policy, vision=True)
    # a 3 s command: looks 1 s and 2 s after its start (none at its end: the decision follows there anyway)
    walk = [(round(t, 2), r['index'], round(r['running_s'], 2), r['planned_left_s']) for t, r in commander.looks if r['index'] == 0]
    assert [w[2:] for w in walk] == [(1., 2.), (2., 1.)]
    assert len(commander.looks) == 4 and policy.checks == 4 and len(policy.frames) == 3
    ends = [r for r in read_jsonl(tmp_path/'s'/'loop'/'commands.jsonl') if r['kind'] == 'end']
    assert [e['status'] for e in ends] == ['completed', 'completed'] and all('stopped' not in e for e in ends)
    looks = read_jsonl(tmp_path/'s'/'loop'/'watch.jsonl')
    assert [k['check'] for k in looks] == [0, 1, 2, 3] and all(k['halt'] is None and not k['stop'] for k in looks)
    # the same commands without stream: the same rows are sent, in the same order
    plain = CommandLoopPolicy(None, None, tmp_path/'p', config={'budgets': {'start_hold_s': 0.}}, task_text='t',
                              planner=LongPlanner(chunks=6),
                              commander=ListCommander([{'type': 'walk', 'forward_m': .5}, {'type': 'hand', 'left': 'close'}], True))
    rows = lambda rs: np.concatenate([np.asarray(r['action_chunk']) for r in rs])
    assert np.array_equal(rows(responses), rows(drive(plain, vision=True)))
    assert json.loads((tmp_path/'s'/'loop'/'summary.json').read_text())['checks'] == 4
    assert 'checks' not in json.loads((tmp_path/'p'/'loop'/'summary.json').read_text())


@pytest.mark.parametrize('keep', [0, 1])
def test_a_stop_ends_the_command_and_the_next_decision_follows(tmp_path, monkeypatch, keep):
    commander = Watcher([{'type': 'walk', 'forward_m': .5}, {'type': 'hand', 'left': 'close'}], stop_at=[0])
    planner = LongPlanner(chunks=6, keep=keep)
    policy = stream_policy(tmp_path, commander, planner, monkeypatch)
    drive(policy, vision=True)
    rows = read_jsonl(tmp_path/'loop'/'commands.jsonl')
    end = [r for r in rows if r['kind'] == 'end'][0]
    # the walk starts at 0.1 s (the first decision waits 5 rows for its capture) and is looked at 1 s later
    assert planner.halts == [pytest.approx(1.1)] and end['status'] == 'interrupted'
    # cut at once: the command ends at the look; a walk that goes on to its next safe row ends after those rows
    assert end['duration_s'] == pytest.approx(1.5 if keep else 1.)
    assert end['stopped']['reason'] == 'test' and end['stopped']['check'] == 0
    assert len([1 for _, r in commander.looks if r['index'] == 0]) == 1          # no look after the stop
    second = commander.seen[1][0]
    assert second['last_command']['status'] == 'interrupted' and second['last_command']['stopped_after_s'] == pytest.approx(1.)
    assert 'stopped_because' not in second['last_command']
    assert second['time_s'] == pytest.approx(1.7 if keep else 1.1)     # cut at once: decided on the look's own capture
    assert [r['type'] for r in rows if r['kind'] == 'start'] == ['walk', 'hand']


def test_the_reason_of_a_stop_reaches_the_next_decision_only_when_asked(tmp_path, monkeypatch):
    commander = Watcher([{'type': 'walk', 'forward_m': .5}, {'type': 'hand', 'left': 'close'}], stop_at=[0])
    drive(stream_policy(tmp_path, commander, LongPlanner(chunks=6), monkeypatch, tell_reason=True), vision=True)
    assert commander.seen[1][0]['last_command']['stopped_because'] == 'test'
    frozen = stream_qwen.exp10_codex.frozen_prompt(CONFIG)
    plain, told = stream_qwen.stream_template(frozen), stream_qwen.stream_template(frozen, True)
    assert told.replace(stream_qwen.REASON[1], stream_qwen.REASON[0]) == plain and 'stopped_because' not in plain
    spec = CONFIG['commanders']
    rest = lambda s: {k: v for k, v in s.items() if k not in ('stream', '_about')}
    assert rest(spec['qwen_stream_reason']) == rest(spec['qwen_stream'])
    assert spec['qwen_stream_reason']['stream'] == {**spec['qwen_stream']['stream'], 'tell_reason': True}
    assert stream_qwen.make_commander(spec['qwen_stream_reason'], CONFIG, None, 'simple_xmove_pick').template == told
    assert stream_qwen.make_commander(spec['qwen_stream'], CONFIG, None, 'simple_xmove_pick').template == plain


def test_looks_have_their_own_budget_and_stream_needs_halt_and_watch(tmp_path, monkeypatch):
    commander = Watcher([{'type': 'walk', 'forward_m': .5}])
    policy = stream_policy(tmp_path, commander, LongPlanner(chunks=12), monkeypatch, max_checks=2)
    drive(policy, vision=True)
    assert len(commander.looks) == 2
    with pytest.raises(ValueError):
        stream_policy(tmp_path/'a', commander, StandInPlanner(), monkeypatch)
    with pytest.raises(ValueError):
        stream_policy(tmp_path/'b', ListCommander([]), LongPlanner(), monkeypatch)


# ---- the planner's halt ------------------------------------------------------------------------------------
def walking_rows(lifted):
    """40-d rows standing, the left foot off the ground at the rows of ``lifted``."""
    q, root = standing()
    names = list(G1_JOINT_NAMES)
    up = q.copy()
    up[names.index('left_hip_pitch_joint')], up[names.index('left_knee_joint')] = -.6, 1.0
    rows = np.zeros((len(lifted), 40))
    rows[:, 2], rows[:, 3], rows[:, 6] = root[2], 1., 1.          # upright: columns x = (1,0,0), y = (0,1,0)
    for i, off in enumerate(lifted):
        rows[i, 9:38] = up if off else q
    return rows


def test_halt_cuts_a_walk_at_the_next_row_with_both_feet_down(tmp_path):
    q, root = standing()
    obs = sample(0., q, root)
    heights = feet_height(walking_rows([False, True]), FK)
    assert heights[1, 0] > heights[0, 0]+.03 and abs(heights[1, 1]-heights[0, 1]) < 1e-9
    planner = KinematicPlanner(tmp_path, fk=FK)
    # mid-step now, both feet down again at row 12
    planner.queue, planner.move = walking_rows([True]*12+[False]*3+[True]*20+[False]*10), {'root_xy': [1., 0.], 'yaw_deg': 0.}
    planner.reach, planner.squeeze_pending = {'goals': {}}, True
    done = planner.halt(obs)
    assert (done['how'], done['rows_left'], done['rows_dropped']) == ('both_feet_down', 13, 32) and planner.pending() == 13
    assert planner.move is None and planner.reach is None and not planner.squeeze_pending
    request = {'observation': {'oracle_history': [obs]}}
    assert len(planner.chunk(request)) == 13 and planner.chunk(request) is None       # no correction walk follows
    # both feet down now: one more row; never within halt_walk_s: walked to its end
    planner.queue, planner.move = walking_rows([False]*5+[True]*5), {'root_xy': [1., 0.], 'yaw_deg': 0.}
    assert planner.halt(obs)['rows_left'] == 1
    planner.queue, planner.move = walking_rows([True]*70+[False]*5), {'root_xy': [1., 0.], 'yaw_deg': 0.}
    done = planner.halt(obs)
    assert (done['how'], done['rows_left']) == ('walked_to_end', 75) and planner.move is None


def test_halt_cuts_anything_else_at_once_and_keeps_the_lean_it_reached(tmp_path):
    q, root = standing()
    planner = KinematicPlanner(tmp_path, fk=FK)
    planner.queue = walking_rows([False]*40)
    assert planner.halt(sample(0., q, root)) == {'time': 0., 'how': 'cut', 'rows_dropped': 40, 'rows_left': 0, 'torso': [0, 0]}
    assert planner.chunk({'observation': {'oracle_history': [sample(0., q, root)]}}) is None
    # a lean from 0 to 30 degrees stopped where the reference is at about 11: the next plan starts from 10
    leaning = q.copy()
    leaning[list(G1_JOINT_NAMES).index('waist_pitch_joint')] = np.radians(11.)
    planner.queue, planner.torso_before, planner.torso = walking_rows([False]*40), (0, 0), (30, 0)
    assert planner.halt(sample(0., leaning, root))['torso'] == [10, 0] and planner.torso == (10, 0)
    planner.queue = None
    assert planner.halt(sample(0., q, root))['how'] == 'nothing_left'


# ---- the commander -----------------------------------------------------------------------------------------
class FakeBackend:
    name = 'fake'

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def ask(self, images, prompt, max_tokens, think=False):
        self.asked.append((images, prompt, max_tokens, think))
        return {'text': self.replies.pop(0), 'latency_s': .1, 'input_tokens': 10, 'output_tokens': 5}


class FakeLoop:
    def __init__(self, run):
        self.run, self.start_time, self.frames = run, 10., []


SIZE = (640, 360)
K = np.array([[224.07, 0, 320.], [0, 224.07, 180.], [0, 0, 1.]])
R = np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])       # camera looking along world +x: right = -y, down = -z
T = np.array([0., 0., 1.2])


def capture(loop, index, time_s, depth_m=2.):
    folder = loop.run/'loop'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'capture-{index:03d}.npz'
    rgb = np.full((SIZE[1], SIZE[0], 3), 40*index, np.uint8)
    np.savez_compressed(path, rgb=rgb, depth=np.full((SIZE[1], SIZE[0]), depth_m, np.float32), K=K,
                        camera_position_live=T, camera_rotation_live=R, time=loop.start_time+time_s)
    loop.frames = (loop.frames+[{'path': str(path), 'time': loop.start_time+time_s}])[-3:]
    return Image.fromarray(rgb)


def observation(time_s):
    q, root = standing()
    return {'task': 'move forward to pick up the cracker box', 'time_s': time_s, 'budget': {'commands_left': 40, 'time_left_s': None},
            'robot': {'pelvis': root.tolist(), 'heading_deg': 0., 'torso_pitch_deg': 0., 'wrists': {}, 'hands': {}},
            'objects': [{'name': 'cracker_box', 'position': [9.123, 8.456, 7.789]}], 'last_command': None, 'recent_commands': []}


def commander(tmp_path, replies, stream):
    frozen = stream_qwen.exp10_codex.frozen_prompt(CONFIG)
    backend = FakeBackend(replies)
    args = (stream_qwen.stream_template(frozen), stream_qwen.WATCH, 400, 40, 3) if stream else (stream_qwen.turn_template(frozen),)
    c = QwenCommander(backend, CONFIG['limits'], *args)
    c.bind(FakeLoop(tmp_path))
    return c, backend


def test_a_measure_request_in_thousandths_gives_the_world_point(tmp_path):
    c, backend = commander(tmp_path, ['{"type": "measure", "pixels": [[500, 500], [750, 250]], "note": {"box": null}}',
                                      '{"type": "walk", "forward_m": 0.6, "note": {"box": [2.0, 0.1, 0.9]}}'], stream=False)
    image = capture(c.loop, 0, 0.)
    record = c.next(observation(0.), image)
    assert record['command']['type'] == 'walk' and record['error'] is None and c.box == [2.0, .1, .9]
    assert [len(asked[0]) for asked in backend.asked] == [1, 1] and backend.asked[0][2:] == (400, False)
    first, second = backend.asked[0][1], backend.asked[1][1]
    assert '9.123' not in first and 'cracker_box' not in first.split('OBSERVATION')[1] and '"frames"' not in first
    shown = json.loads(second.split('no object positions are given)\n')[1].split('\n')[0])
    camera, results = shown['camera'], shown['measurements']
    # the block's intrinsics are in the 0..1000 units: the prompt's formula gives back the point that was named
    for result in results:
        point = np.asarray(result['point'])
        local = R.T @ (point-T)
        u = camera['cx']+camera['fx']*local[0]/local[2]
        v = camera['cy']+camera['fy']*local[1]/local[2]
        assert np.allclose([u, v], result['pixel'], atol=.6) and result['depth_m'] == 2.
    assert np.allclose(results[0]['point'], [2., 0., 1.2], atol=.01)            # the image centre, 2 m ahead
    assert results[1]['point'][1] < -.5 and results[1]['point'][2] > 1.5         # right of and above the centre
    assert shown['budget']['measures_left'] == 29 and np.allclose(to_pixel((1000, 1000), SIZE), (639, 359))
    assert camera_block(K, R, T, SIZE)['fx'] == pytest.approx(224.07*1000/639, abs=.05)
    rows = read_jsonl(tmp_path/'loop'/'vision.jsonl')
    assert [r['kind'] for r in rows] == ['measure', 'command']


def test_bad_measure_requests_are_refused(tmp_path):
    c, _ = commander(tmp_path, ['{"type": "measure", "pixels": [[1200, 10]]}', '{"type": "measure", "pixels": []}', 'no json'], False)
    image = capture(c.loop, 0, 0.)
    assert 'outside the image' in c.next(observation(0.), image)['error']
    assert 'measure_pixels' in c.next(observation(0.), image)['error'] or '"pixels"' in c.next(observation(0.), image)['error']


def test_the_streaming_cell_shows_the_last_frames_and_reads_a_look(tmp_path):
    c, backend = commander(tmp_path, ['{"type": "continue"}', 'Stop. {"type": "stop", "reason": "the box moved"}', 'hmm',
                                      '{"type": "hand", "right": "close", "note": {"box": null}}'], stream=True)
    running = {'index': 0, 'command': {'type': 'walk', 'forward_m': .6, 'left_m': 0.}, 'running_s': 1.0, 'planned_left_s': 2.5}
    capture(c.loop, 0, 0.)
    image = capture(c.loop, 1, 1.)
    look = c.watch(observation(1.), image, running)
    assert (look['stop'], look['valid'], look['images']) == (False, True, 2) and backend.asked[0][2:] == (40, False)
    prompt = backend.asked[0][1]
    assert '"frames": [{"image": 1, "time_s": 0.0}, {"image": 2, "time_s": 1.0}]' in prompt and '"forward_m": 0.6' in prompt
    assert '9.123' not in prompt and '{' + 'running}' not in prompt and 'move forward to pick up the cracker box' in prompt
    capture(c.loop, 2, 2.)
    image = capture(c.loop, 3, 3.)
    look = c.watch(observation(3.), image, running)
    assert (look['stop'], look['reason'], look['images']) == (True, 'the box moved', 3)
    images = backend.asked[1][0]
    assert [int(np.asarray(i)[0, 0, 0]) for i in images] == [40, 80, 120]        # the last three, oldest first
    look = c.watch(observation(3.), image, running)
    assert (look['stop'], look['valid']) == (False, False)                       # neither answer: continue
    record = c.next(observation(3.), image)
    assert record['command'] == {'type': 'hand', 'right': 'close'} and len(backend.asked[3][0]) == 3
    assert '"frames": [{"image": 1, "time_s": 1.0}, {"image": 2, "time_s": 2.0}, {"image": 3, "time_s": 3.0}]' in backend.asked[3][1]


def test_the_backend_sends_every_image_and_enlarges_the_last(tmp_path):
    sent = []

    def post(url, headers, body, timeout):
        sent.append(body)
        return 200, {'choices': [{'message': {'content': '{"type": "continue"}'}}], 'model': 'm',
                     'usage': {'prompt_tokens': 7, 'completion_tokens': 3}}
    backend = FramesBackend({**CONFIG['qwen_local']}, post)
    frames = [Image.new('RGB', SIZE, (i, i, i)) for i in (10, 20, 30)]
    reply = backend.ask(frames, 'question', 40)
    assert reply['text'] == '{"type": "continue"}' and reply['images'] == 3 and not reply['infra_failure']
    body = sent[0]
    content = body['messages'][0]['content']
    assert [part['type'] for part in content] == ['image_url']*3+['text'] and content[3]['text'] == 'question'
    assert body['max_tokens'] == 40 and body['temperature'] == 0 and body['model'] == 'Qwen/Qwen3.8-27B'
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    sizes = [Image.open(io.BytesIO(base64.b64decode(part['image_url']['url'].split(',', 1)[1]))).size for part in content[:3]]
    assert sizes == [SIZE, SIZE, (1280, 720)]
    replies = iter(['<think>the box {"type": "walk"} is ahead</think>\n\n{"type": "done"}', '<think>cut off while thin'])
    backend.post = lambda url, headers, body, timeout: (200, {'choices': [{'message': {'content': next(replies)}}], 'usage': {}})
    thought = backend.ask(frames[-1:], 'q', 4096, think=True)
    assert (thought['text'], thought['reasoning_chars']) == ('{"type": "done"}', 40)
    assert backend.ask(frames[-1:], 'q', 4096, think=True)['text'] == ''
    backend.post = post
    del sent[1:]
    backend.ask(frames[-1:], 'again', 2048, think=True)
    assert len(sent[1]['messages'][0]['content']) == 2 and sent[1]['max_tokens'] == 2048 and backend.earlier == []
    assert sent[1]['chat_template_kwargs'] == {'enable_thinking': True} and not backend.think
    # the server reads them back in order
    import qwen_serve
    text, images = qwen_serve.parts_of(content)
    assert text == 'question' and [i.size for i in images] == sizes and images[0].getpixel((0, 0)) == (10, 10, 10)
    assert qwen_serve.parts_of('plain') == ('plain', [])
    assert qwen_serve.split_thinking('<think>the box {"x": 1} is left</think>\n\n{"type": "done"}', True) == \
        ('\n\n{"type": "done"}', 'the box {"x": 1} is left')
    assert qwen_serve.split_thinking('<think>cut off while thin', True) == ('', '<think>cut off while thin')
    assert qwen_serve.split_thinking('{"type": "done"}', False) == ('{"type": "done"}', '')


ROBOT = {'robot': {'pelvis': [0., 0., .75], 'heading_deg': 0.}}


# ---- the no-model check ------------------------------------------------------------------------------------
def test_stream_check_stops_what_the_schedule_names_and_issues_the_step_again():
    class Script:
        index = 0

    class Reference:
        script = Script()

        def next(self, observation, image=None, error=None):
            self.script.index += 1
            return {'command': {'type': 'walk'}, 'error': None, 'raw': None, 'source': 'scripted'}
    check = StreamCheck(Reference(), CONFIG['commanders']['stream_check']['stops'])
    run = lambda index, kind: check.watch({}, None, {'index': index, 'command': {'type': kind}})['stop']
    assert [run(0, 'walk'), run(0, 'walk'), run(1, 'walk'), run(2, 'hand_pose'), run(3, 'hand_pose'), run(3, 'hand_pose')] == \
        [True, False, False, True, False, False]
    check.next({**ROBOT, 'last_command': None})
    check.next({**ROBOT, 'last_command': {'status': 'interrupted'}})
    assert Reference.script.index == 1                                           # the stopped step again
    check.next({**ROBOT, 'last_command': {'status': 'completed'}})
    assert Reference.script.index == 2
    # a prelude is issued first, each command once even when it was stopped
    spec = CONFIG['commanders']['stream_check_walks']
    walks = StreamCheck(Reference(), spec['stops'], spec['prelude'])
    robot = ROBOT
    first = walks.next({**robot, 'last_command': None})
    assert first['command'] == {'type': 'walk', 'forward_m': -.6, 'left_m': 0.} and first['error'] is None
    kinds = [walks.next({**robot, 'last_command': {'status': 'interrupted'}})['command']['type'] for _ in range(4)]
    assert kinds == ['walk', 'turn', 'turn', 'walk'] and Reference.script.index == 2
    walks.next({**robot, 'last_command': {'status': 'interrupted'}})                # the pick's first step, not repeated
    assert Reference.script.index == 3
    # the stopped turns left it turned: one turn back to the starting heading before the script
    turned = StreamCheck(Reference(), [], [{'type': 'turn', 'left_deg': 60}])
    at = lambda heading: {'robot': {'pelvis': [0., 0., .75], 'heading_deg': heading}, 'last_command': {'status': 'interrupted'}}
    assert turned.next(at(10.))['command']['type'] == 'turn'
    assert turned.next(at(37.5))['command'] == {'type': 'turn', 'left_deg': -27.5}
    index = Reference.script.index
    turned.next(at(10.4))
    assert Reference.script.index == index+1


# ---- the reader ----------------------------------------------------------------------------------------------
def test_the_reader_counts_successes_stages_looks_and_stops(tmp_path):
    import exp15_read

    def run(name, success_step, lift5, closes_at, note, looks):
        folder = tmp_path/name
        (folder/'loop').mkdir(parents=True)
        steps = []
        for i in range(1, 1001):
            x = min(.02*i, 1.)                                    # the pelvis walks 1 m toward a box 1.4 m ahead
            steps.append({'step': i, 'root': [x, 0, .75, 1, 0, 0, 0], 'box': [1.4, 0, .9+(.1 if lift5 and i >= lift5 else 0)],
                          'wrists': [[x+.3, .2, .9], [x+.3, 0, .9]], 'hands': [0, 1. if closes_at and i >= closes_at else 0.]})
        (folder/'bridge-steps.jsonl').write_text('\n'.join(json.dumps(s) for s in steps))
        (folder/'bridge-summary.json').write_text(json.dumps({
            'success_step': success_step, 'lift_5cm_step': lift5, 'max_box_lift_m': .1 if lift5 else 0., 'fell': False,
            'fall_step': None, 'steps': 1000, 'loop_summary': {'end_reason': 'commander_done'}}))
        (folder/'loop'/'vision.jsonl').write_text('\n'.join(json.dumps(v) for v in [
            {'time_s': 0., 'kind': 'measure', 'note_box': None, 'latency_s': 2.},
            {'time_s': 0., 'kind': 'command', 'note_box': note, 'latency_s': 4.}]))
        (folder/'loop'/'commands.jsonl').write_text('\n'.join(json.dumps(c) for c in [
            {'kind': 'start', 'type': 'walk'}, {'kind': 'end', 'type': 'walk', 'status': 'interrupted' if looks else 'completed'}]))
        if looks:
            (folder/'loop'/'watch.jsonl').write_text('\n'.join(json.dumps(k) for k in looks))
    look = lambda stop: {'running': {'running_s': 1., 'command': {'type': 'walk'}}, 'stop': stop, 'valid': True, 'latency_s': 1., 'time': 1.,
                         'reason': 'table ahead' if stop else None, 'halt': {'how': 'both_feet_down'} if stop else None}
    run('dr-level-0-0', 500, 450, 400, [1.42, 0., .93], [look(False), look(True)])
    run('dr-level-0-1', 900, 850, 800, [1.9, 0., .9], [])         # succeeds only after the 800-step limit
    run('dr-level-hard-0', None, None, None, None, [])
    out = exp15_read.cell(tmp_path, 800)
    assert (out['episodes'], out['success'], out['success_at_run_limit']) == (3, 1, 2)
    assert out['success_by_level'] == {'dr-level-0': '1/2', 'dr-level-hard': '0/1'}
    assert out['stages'] == {'estimate_ok': 1, 'near': 3, 'closed_near': 2, 'lift5': 1}
    assert (out['looks'], out['stops'], out['stops_by_type'], out['stops_how']) == (2, 1, {'walk': 1}, {'both_feet_down': 1})
    assert out['calls'] == 6 and out['call_kinds'] == {'measure': 3, 'command': 3} and out['latency_s_median'] == 3.
    assert out['command_statuses'] == {'interrupted': 1, 'completed': 2} and out['stop_reasons'] == ['table ahead']
    gap = out['pelvis_to_box_m']
    assert gap['start'][1] == pytest.approx(1.38) and gap['min'][1] == gap['end'][1] == pytest.approx(.4)
    assert gap['at_stops'] == [pytest.approx(.4)]*3                # the stop at 1.0 s: step 50, the pelvis 1 m along
    assert (out['box_pushed_over_5cm'], out['episodes_with_a_box_estimate']) == (2, 2)
