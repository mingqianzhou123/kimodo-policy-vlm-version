"""Three interchangeable image+text backends: a resident local Qwen, and OpenAI / Gemini over HTTPS.

Every backend has ``generate(image, prompt, max_tokens)`` and returns one record with the reply text,
the latency of that call, token counts and whatever is needed to reproduce it later. API keys are read
from the environment and never stored.
"""
import base64
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


class QwenBackend:
    """Loads the weights once and keeps them on the GPU, so a call's latency is inference only."""
    name = 'qwen'

    def __init__(self, model_path):
        import torch
        import transformers
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        start = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda:0').eval()
        manifest = model_path/'download-manifest.json'
        self.info = {'model': model_path.name, 'model_version': json.loads(manifest.read_text()) if manifest.is_file() else None,
                     'load_s': time.perf_counter()-start, 'transformers_version': transformers.__version__,
                     'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
                     'weights_memory_mib': torch.cuda.memory_allocated()/2**20}
        self.generate(Image.new('RGB', (640, 480)), 'Describe the image in one word.', 8)  # first-call set-up is not a latency sample
        torch.cuda.reset_peak_memory_stats()

    def generate(self, image, prompt, max_tokens):
        torch = self.torch
        torch.cuda.synchronize()
        start = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        text = self.processor.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        torch.cuda.synchronize()
        return {'text': text, 'latency_s': time.perf_counter()-start, 'prompt': prompt, 'max_tokens': max_tokens,
                'image_sha256': hashlib.sha256(png_bytes(image)).hexdigest(),
                'input_tokens': int(inputs['input_ids'].shape[1]), 'output_tokens': int(output.shape[1]-inputs['input_ids'].shape[1])}

    def memory(self):
        return {'peak_allocated_mib': self.torch.cuda.max_memory_allocated()/2**20,
                'peak_reserved_mib': self.torch.cuda.max_memory_reserved()/2**20}


def api_opener():
    """urllib's opener for the hosted APIs: the launcher (run_oracle.py) keeps the proxy off for local traffic and
    passes it as KVLA_API_HTTPS_PROXY / KVLA_API_HTTP_PROXY for these calls; without them, the usual environment."""
    proxies = {k: os.environ[f'KVLA_API_{k.upper()}_PROXY'] for k in ('https', 'http') if os.environ.get(f'KVLA_API_{k.upper()}_PROXY')}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies)) if proxies else urllib.request.build_opener()


def post_json(url, headers, body, timeout, local=False):
    request = urllib.request.Request(url, json.dumps(body).encode(), {**headers, 'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else api_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, {'error_body': exc.read().decode(errors='replace')[:2000]}


TRANSIENT = (None, 408, 429, 500, 502, 503, 504)   # no reply (connection, proxy, timeout) or a server-side hiccup


def redacted(text, key):
    """An error body as it may be logged: the key and anything shaped like one removed."""
    text = str(text)
    if key:
        text = text.replace(key, '[key]')
    return re.sub(r'(sk-|AIza)[A-Za-z0-9_*\-]{6,}', '[key]', text)


class ApiBackend:
    """Shared part of the hosted backends. The exact model version comes from the config; there is no default.

    ``config['transport_retries']`` (default 0): a call that got no reply or a transient HTTP status is sent again
    that many times (waits ``retry_wait_s``); the record counts the retries and, if all failed, says
    ``infra_failure``: a connection problem, not the model's reply. Headers (the key) are never in the record."""
    key_variable = None

    def __init__(self, config, post=post_json, sleep=time.sleep):
        if not config.get('model'):
            raise SystemExit(f"Set the exact model version for '{self.name}' in agentic/pilot_experiments/experiment3_pointing/pointing-backends.json (field 'model')")
        self.key = os.environ.get(self.key_variable) if self.key_variable else None
        if self.key_variable and not self.key:
            raise SystemExit(f'{self.key_variable} is not set: put it in agentic/env.local.sh and source that file')
        self.config, self.post, self.sleep = config, post, sleep
        self.info = {'model': config['model'], 'base_url': config['base_url'], 'request': config.get('request', {}),
                     'price_per_million_tokens_usd': config.get('price_per_million_tokens_usd')}

    def cost(self, input_tokens, output_tokens):
        price = self.config.get('price_per_million_tokens_usd') or {}
        if None in (input_tokens, output_tokens, price.get('input'), price.get('output')):
            return None
        return (input_tokens*price['input']+output_tokens*price['output'])/1e6

    def generate(self, image, prompt, max_tokens):
        # max_tokens is the local model's budget. Hosted models take their limits from config['request'],
        # because a reasoning model spends an unknown share of any cap on hidden tokens.
        data = png_bytes(image)
        url, headers, body = self.request(prompt, base64.b64encode(data).decode())
        retries, waits, failures = int(self.config.get('transport_retries', 0)), self.config.get('retry_wait_s', [5, 15, 30, 60]), []
        for attempt in range(retries+1):
            start = time.perf_counter()
            try:
                status, response = self.post(url, headers, body, self.config.get('timeout_s', 120))
            except OSError as exc:  # no reply at all; the elapsed time is still the cost of this call
                status, response = None, {'error_body': repr(exc)}
            latency = time.perf_counter()-start
            if status not in TRANSIENT or attempt == retries:
                break
            failures.append({'http_status': status, 'error': redacted((response or {}).get('error_body', ''), self.key)[:200]})
            self.sleep(waits[min(attempt, len(waits)-1)])
        record = {'text': '', 'latency_s': latency, 'prompt': prompt, 'image_sha256': hashlib.sha256(data).hexdigest(),
                  'http_status': status, 'response': response, 'input_tokens': None, 'output_tokens': None,
                  'model_version': None, 'request': self.config.get('request', {}),
                  'transport_retries': len(failures), 'transport_failures': failures,
                  'infra_failure': status in TRANSIENT}
        if status in (400, 403) and 'location is not supported' in str((response or {}).get('error_body', '')).lower():
            # The service refuses the region the request leaves from (Gemini: "User location is not supported for the
            # API use."): the route, not the model's reply. Ends the episode as an infrastructure failure (experiment 5,
            # 2026-12-08: the dev boxes' proxy left from Hong Kong).
            record['infra_failure'] = record['region_refused'] = True
        body_text = str((response or {}).get('error_body', '')).lower()
        if status == 402 or (status in (400, 403, 429) and any(w in body_text for w in ('credits are depleted', 'prepayment', 'billing', 'insufficient_quota', 'no credits'))):
            # The account cannot pay (Gemini 402 "Your prepayment credits are depleted", OpenAI "insufficient_quota"): the
            # account, not the model's reply. Ends the episode as an infrastructure failure (experiment 5, 2026-12-09).
            record['infra_failure'] = record['billing_refused'] = True
        if status != 200:
            record['error_summary'] = redacted((response or {}).get('error_body', ''), self.key)[:300]
            record['response'] = {k: redacted(v, self.key) for k, v in (response or {}).items()}
        if status == 200:
            record.update(self.read(response))
        record['cost_usd'] = self.cost(record['input_tokens'], record['output_tokens'])
        return record


class OpenAIBackend(ApiBackend):
    name, key_variable = 'openai', 'OPENAI_API_KEY'

    def request(self, prompt, image_b64):
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+image_b64}}, {'type': 'text', 'text': prompt}]
        return (self.config['base_url'].rstrip('/')+'/chat/completions', {'Authorization': 'Bearer '+self.key},
                {'model': self.config['model'], 'messages': [{'role': 'user', 'content': content}], **self.config.get('request', {})})

    def read(self, response):
        usage = response.get('usage') or {}
        return {'text': response['choices'][0]['message'].get('content') or '', 'model_version': response.get('model'),
                'input_tokens': usage.get('prompt_tokens'), 'output_tokens': usage.get('completion_tokens')}


class GeminiBackend(ApiBackend):
    name, key_variable = 'gemini', 'GEMINI_API_KEY'

    def request(self, prompt, image_b64):
        parts = [{'inlineData': {'mimeType': 'image/png', 'data': image_b64}}, {'text': prompt}]
        return (f"{self.config['base_url'].rstrip('/')}/models/{self.config['model']}:generateContent", {'x-goog-api-key': self.key},
                {'contents': [{'role': 'user', 'parts': parts}], **self.config.get('request', {})})

    def read(self, response):
        usage = response.get('usageMetadata') or {}
        parts = ((response.get('candidates') or [{}])[0].get('content') or {}).get('parts') or []
        billed = [usage.get(k) for k in ('candidatesTokenCount', 'thoughtsTokenCount') if usage.get(k) is not None]
        return {'text': ''.join(p.get('text', '') for p in parts if not p.get('thought')), 'model_version': response.get('modelVersion'),
                'input_tokens': usage.get('promptTokenCount'), 'output_tokens': sum(billed) if billed else None}


class LocalOpenAIBackend(OpenAIBackend):
    """A model served on this machine behind an OpenAI-compatible endpoint (vLLM's ``vllm serve``): no key, no
    proxy. One server answers every episode; ``config['request']`` carries the decoding settings."""
    name, key_variable = 'vllm', None

    def __init__(self, config, post=None, sleep=time.sleep):
        super().__init__(config, post or (lambda url, headers, body, timeout: post_json(url, headers, body, timeout, local=True)), sleep)

    def request(self, prompt, image_b64):
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+image_b64}}, {'type': 'text', 'text': prompt}]
        return (self.config['base_url'].rstrip('/')+'/chat/completions', {},
                {'model': self.config['model'], 'messages': [{'role': 'user', 'content': content}], **self.config.get('request', {})})


def model_names(event):
    """Every value under a key naming a model ('model', 'model_slug', ...) anywhere in a Codex CLI JSON event."""
    found = set()
    stack = [event]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if isinstance(value, str) and key.lower() in ('model', 'model_slug', 'model_name', 'model_id'):
                    found.add(value)
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    return found


class CodexCliBackend:
    """A model reached through the official Codex CLI (``codex exec``) signed in with the user's ChatGPT subscription,
    not the paid API (experiment 5, 2026-12-09). One process per call:

        codex exec --ephemeral --skip-git-repo-check -s read-only -C <empty dir> --json -o <reply file>
                   -c model_reasoning_effort="<effort>" -m <model> -i <image> -- "<prompt>" < /dev/null

    The prompt goes as an argument (with the image attached by ``-i``); stdin is closed, or the CLI waits on it. Codex
    adds its own instructions (about 25k input tokens per call), so this is "<model> through Codex CLI", not the bare
    model. The binary comes from ``$CODEX_BIN`` (default ``codex``) and the sign-in from ``$CODEX_HOME``; neither is
    read or logged here. The record keeps usage, latency, the Codex version, the model, and any event item that is not
    the assistant's message (the CLI running a command or reading a file). A call that does not end with an assistant
    message (usage limit, rate limit, sign-in expired, no connection, timeout) is an infrastructure failure, not the
    model's reply."""
    name = 'codex'

    def __init__(self, config, run=None):
        import shutil
        if not config.get('model'):
            raise SystemExit('Set the model for the codex backend (field model)')
        self.config = config
        self.binary = os.environ.get('CODEX_BIN') or shutil.which('codex') or 'codex'
        self.run = run or __import__('subprocess').run
        self.version = None

    @staticmethod
    def environment():
        """The CLI's environment: as the hosted APIs, the launcher's proxy for these calls (KVLA_API_*_PROXY, set by
        run_oracle.py, which keeps the usual proxy variables off for local traffic) put back as the usual variables;
        local addresses stay direct. Without them, the environment as it is."""
        env = dict(os.environ)
        for k in ('https', 'http'):
            value = os.environ.get(f'KVLA_API_{k.upper()}_PROXY')
            if value:
                env[f'{k}_proxy'] = env[f'{k.upper()}_PROXY'] = value
        if any(os.environ.get(f'KVLA_API_{k}_PROXY') for k in ('HTTPS', 'HTTP')):
            env['NO_PROXY'] = env['no_proxy'] = '127.0.0.1,localhost,::1'
            for k in ('ALL_PROXY', 'all_proxy'):
                env.pop(k, None)
        return env

    def codex_version(self):
        if self.version is None:
            try:
                out = self.run([self.binary, '--version'], capture_output=True, text=True, timeout=30,
                               stdin=__import__('subprocess').DEVNULL, env=self.environment())
                self.version = (out.stdout or '').strip().splitlines()[-1] if out.stdout else None
            except Exception as exc:     # noqa: BLE001 - recorded, not fatal
                self.version = f'unknown ({type(exc).__name__})'
        return self.version

    def generate(self, image, prompt, max_tokens):
        import subprocess
        import tempfile
        data = png_bytes(image)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='kvla-codex-') as tmp:
            tmp = Path(tmp)
            work = tmp/'empty'
            work.mkdir()
            picture, reply = tmp/'image.png', tmp/'reply.txt'
            picture.write_bytes(data)
            effort = self.config.get('reasoning_effort', 'medium')
            command = [self.binary, 'exec', '--ephemeral', '--skip-git-repo-check', '-s', 'read-only', '-C', str(work), '--json',
                       '-o', str(reply), '-c', f'model_reasoning_effort="{effort}"', '-m', self.config['model'],
                       '-i', str(picture), '--', prompt]
            try:
                done = self.run(command, capture_output=True, text=True, timeout=self.config.get('timeout_s', 300),
                                stdin=subprocess.DEVNULL, env=self.environment())
                stdout, stderr, code, timed_out = done.stdout or '', done.stderr or '', done.returncode, False
            except subprocess.TimeoutExpired as exc:
                stdout, stderr, code, timed_out = (exc.stdout or ''), (exc.stderr or ''), None, True
                stdout = stdout.decode() if isinstance(stdout, bytes) else stdout
                stderr = stderr.decode() if isinstance(stderr, bytes) else stderr
            text = reply.read_text().strip() if reply.exists() else ''
        latency = time.perf_counter()-start
        usage, items, errors, message, reasoning, notices, turn = {}, [], [], None, 0, [], False
        reported, kinds = set(), []
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get('type', '')
            kinds.append(kind)
            reported.update(model_names(event))
            if kind == 'turn.started':
                turn = True
            if kind == 'turn.completed':
                usage = event.get('usage') or {}
            elif kind == 'item.completed':
                item = event.get('item') or {}
                kind_of = item.get('type') or item.get('item_type')
                if kind_of == 'error' and not turn:
                    # a notice of the CLI itself before the model's turn (e.g. the optional code-mode host is not
                    # installed, so that feature stays off): recorded, not the model acting
                    notices.append(str(item.get('message') or item.get('text') or '')[:200])
                elif kind_of == 'agent_message':
                    message = item.get('text', message)
                elif kind_of == 'reasoning':
                    reasoning += 1
                else:
                    items.append(kind_of)     # a command run, a file read, a web search...: flagged
            elif kind in ('error', 'turn.failed'):
                errors.append(str(event.get('message') or event.get('error') or event)[:300])
        text = text or (message or '')
        failed = timed_out or code not in (0, None) or bool(errors) or not text
        record = {'text': text if not failed else '', 'latency_s': latency, 'prompt': prompt,
                  'image_sha256': hashlib.sha256(data).hexdigest(), 'http_status': None, 'response': None,
                  'input_tokens': usage.get('input_tokens'), 'output_tokens': usage.get('output_tokens'),
                  'cached_input_tokens': usage.get('cached_input_tokens'), 'model_version': self.config['model'],
                  'request': {'reasoning_effort': self.config.get('reasoning_effort', 'medium'), 'via': 'codex exec'},
                  'codex_version': self.codex_version(), 'non_message_items': items, 'reasoning_items': reasoning, 'cli_notices': notices,
                  'transport_retries': 0, 'transport_failures': [], 'infra_failure': failed, 'cost_usd': None,
                  # experiment 3-11: what the CLI itself reports, to check the model actually used (model_version above
                  # is the one requested)
                  'reported_models': sorted(reported), 'event_types': sorted(set(kinds))}
        if failed:
            record['error_summary'] = ('timeout' if timed_out else f'exit {code}') + ': ' + ' | '.join(errors or [stderr.strip()[-300:]])
            record['codex_failure'] = True
        return record


API_BACKENDS = {'openai': OpenAIBackend, 'gemini': GeminiBackend, 'vllm': LocalOpenAIBackend, 'codex': CodexCliBackend}
