"""Experiment 3-15: Qwen3.8-27B served on this machine behind the chat-completions call the loop's local backend makes,
with any number of images in a message (the streaming cell sends the last few captures).

    <venv with transformers + bitsandbytes>/bin/python qwen_serve.py --model <weights> --name Qwen/Qwen3.8-27B \\
        --port 8791 --cards 3 --four-bit

One copy of the model per card of ``--cards`` (``--four-bit``: NF4, the vision tower and the output layer kept in
bfloat16; without it bfloat16 over the cards of ``--cards`` as one copy). A request's last message is read: its image
parts in order and its text; the reply is decoded greedily up to the request's ``max_tokens``, with thinking off unless the
request says ``"chat_template_kwargs": {"enable_thinking": true}`` (vLLM's field); what the model writes before
``</think>`` is not part of the answer (its length is reported as ``reasoning_chars``; a reply cut off inside its
thinking is an empty answer).
Episodes share the server and wait for a free copy (the simulator is paused while a commander thinks).

POST /v1/chat/completions answers ``choices[0].message.content``, ``model``, ``usage`` and ``seconds``; GET /health
answers once the model is loaded. ``--self-test`` asks the loaded model one question about a grey image and exits.
"""
import argparse
import base64
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

END = '<|im_end|>'


def parts_of(content):
    """(text, [PIL images in order]) of a message's content (a string, or a list of text and image_url parts)."""
    if isinstance(content, str):
        return content, []
    from PIL import Image
    text = ''.join(part.get('text', '') for part in content if part.get('type') == 'text')
    images = [Image.open(io.BytesIO(base64.b64decode(part['image_url']['url'].split(',', 1)[1]))).convert('RGB')
              for part in content if part.get('type') == 'image_url']
    return text, images


def split_thinking(text, think):
    """(answer, reasoning) of a decoded reply: with thinking on, the answer is what follows the last ``</think>``."""
    if '</think>' in text:
        reasoning, answer = text.rsplit('</think>', 1)
        return answer, reasoning.replace('<think>', '')
    return ('', text) if think else (text, '')


def load(a, cards):
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    if a.four_bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_skip_modules=['visual', 'lm_head'])
        return AutoModelForImageTextToText.from_pretrained(a.model, quantization_config=quant, device_map={'': cards[0]},
                                                           use_kernels=False)
    limits = {card: f'{a.memory_gib}GiB' for card in cards}
    return AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map='auto', max_memory=limits,
                                                       use_kernels=False)


def replier(a, cards):
    """``reply(text, images, max_tokens, think) -> (answer, prompt tokens, new tokens, reasoning chars)`` from one copy."""
    import torch
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    model = load(a, cards).eval()

    def reply(text, images, max_tokens, think=False):
        content = [{'type': 'image', 'image': image} for image in images]+[{'type': 'text', 'text': text}]
        out = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=True, add_generation_prompt=True,
                                       enable_thinking=bool(think), return_dict=True, return_tensors='pt')
        first = model.get_input_embeddings().weight.device
        ids = out['input_ids'].to(first)
        extra = {k: out[k] for k in ('pixel_values', 'image_grid_thw', 'mm_token_type_ids') if k in out}
        extra = {k: v.to(first, dtype=model.model.visual.dtype) if v.is_floating_point() else v.to(first)
                 for k, v in extra.items()}
        with torch.no_grad():
            new = model.generate(input_ids=ids, max_new_tokens=max_tokens, do_sample=False,
                                 eos_token_id=tok.convert_tokens_to_ids(END), pad_token_id=tok.pad_token_id, **extra)
        new = new[0, ids.shape[1]:]
        answer, reasoning = split_thinking(tok.decode(new, skip_special_tokens=False), think)
        for special in tok.all_special_tokens:
            answer = answer.replace(special, '')
        return answer.strip(), int(ids.shape[1]), int(len(new)), len(reasoning)
    return reply


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='The weights folder')
    p.add_argument('--name', required=True, help='The model name answered (the configuration\'s model)')
    p.add_argument('--port', type=int, default=8791)
    p.add_argument('--cards', type=int, nargs='+', default=[0])
    p.add_argument('--four-bit', action='store_true')
    p.add_argument('--memory-gib', type=int, default=28, help='Without --four-bit: the most each card holds')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    free, lock, served = queue.Queue(), threading.Lock(), {'replies': 0, 'seconds': 0.}
    for copy in ([[card] for card in a.cards] if a.four_bit else [a.cards]):
        free.put(replier(a, copy))
    if a.self_test:
        from PIL import Image
        reply = free.get()
        grey = Image.new('RGB', (640, 360), (128, 128, 128))
        for images in ([grey], [grey, grey, grey.resize((1280, 720))]):
            begin = time.time()
            for think in (False, True):
                print(json.dumps({'images': len(images), 'think': think,
                                  'reply': reply('What colour are these images? One word.', images, 20+400*think, think),
                                  'seconds': round(time.time()-begin, 2)}), flush=True)
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200, {'status': 'ok', 'model': a.name, 'four_bit': a.four_bit, 'copies_free': free.qsize(), **served})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            if body.get('model') != a.name:
                return self.send(404, {'error': f"this server answers for {a.name}, not {body.get('model')}"})
            text, images = parts_of(body['messages'][-1]['content'])
            reply = free.get()
            begin = time.time()
            try:
                think = bool((body.get('chat_template_kwargs') or {}).get('enable_thinking'))
                out, given, new, reasoning = reply(text, images, int(body.get('max_tokens', 400)), think)
            except Exception as exc:        # answered as a server error, and the server stays up
                return self.send(500, {'error': f'{type(exc).__name__}: {exc}'[:500]})
            finally:
                free.put(reply)
            seconds = time.time()-begin
            with lock:
                served['replies'] += 1
                served['seconds'] += seconds
            self.send(200, {'model': a.name, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': out}}],
                            'usage': {'prompt_tokens': given, 'completion_tokens': new}, 'seconds': round(seconds, 2),
                            'reasoning_chars': reasoning})

    print(json.dumps({'serving': a.name, 'port': a.port, 'four_bit': a.four_bit, 'cards': a.cards}), flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
