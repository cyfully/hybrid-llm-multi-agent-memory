"""Inference adapters. Only the model response and provider usage enter the trace."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from protocol import FORMAT

GPT = 'gpt-6.2-sol'
QWEN = 'Qwen4-35B-A3B-IQ1_S'
WORKSPACE = Path(__file__).resolve().parent


def request(url, payload, token=None):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    for attempt in range(3):
        try:
            with urlopen(Request(url, data, headers), timeout=240) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f'{url}: HTTP {exc.code}') from exc
            delay = exc.headers.get('Retry-After', '')
            time.sleep(min(30, int(delay)) if delay.isdecimal() else 2 ** attempt)
        except (TimeoutError, URLError) as exc:
            if attempt == 2:
                raise RuntimeError(f'{url}: {exc.reason if isinstance(exc, URLError) else exc}') from exc
            time.sleep(2 ** attempt)


def require_usage(usage, input_key, output_key, cached=0):
    if not isinstance(usage.get(input_key), int) or not isinstance(usage.get(output_key), int):
        raise RuntimeError('The inference backend did not return input/output token usage.')
    return dict(input=usage[input_key], output=usage[output_key], cached=cached or 0)


class Qwen:
    name = QWEN
    kind = 'local_llama_cpp'

    def __init__(self, url):
        self.url = url.rstrip('/')

    def preflight(self):
        with urlopen(self.url + '/models', timeout=15) as response:
            models = json.load(response).get('data', [])
        if self.name not in [m.get('id') for m in models]:
            raise RuntimeError(f'Expected local model alias {self.name}.')

    def complete(self, prompt):
        response = request(self.url + '/chat/completions', dict(
            model=self.name, messages=[dict(role='user', content=prompt)],
            temperature=0, seed=42, max_tokens=64, cache_prompt=True,
            chat_template_kwargs={'enable_thinking': False},
            response_format={'type': 'json_schema', 'json_schema': {'name': 'decision', 'schema': FORMAT}},
        ))
        choice = response['choices'][0]
        usage = response.get('usage', {})
        return dict(text=choice['message'].get('content') or '',
                    usage=require_usage(usage, 'prompt_tokens', 'completion_tokens'),
                    finish=choice.get('finish_reason'))


class Responses:
    name = GPT
    kind = 'openai_responses'

    def __init__(self, key_env):
        self.key = os.environ.get(key_env)
        if not self.key:
            raise RuntimeError(f'Set the environment variable {key_env} before running this backend.')

    def complete(self, prompt):
        result = request('https://api.openai.com/v1/responses', dict(
            model=self.name, input=prompt, reasoning={'effort': 'high'}, store=False,
            max_output_tokens=1400,
            text={'format': dict(type='json_schema', name='decision', schema=FORMAT, strict=True)},
        ), self.key)
        content = ''.join(item['text'] for msg in result.get('output', [])
                          for item in msg.get('content', []) if item['type'] == 'output_text')
        usage = result.get('usage', {})
        if not result.get('model', '').startswith(self.name):
            raise RuntimeError(f'Unexpected model returned by OpenAI: {result.get("model")}')
        return dict(text=content, finish=result.get('status'),
                    usage=require_usage(usage, 'input_tokens', 'output_tokens',
                                        usage.get('input_tokens_details', {}).get('cached_tokens', 0)),
                    response_id=result.get('id'))


class Codex:
    name = GPT
    kind = 'codex_cli'

    def __init__(self):
        self.exe = shutil.which('codex')
        if not self.exe:
            raise RuntimeError('Codex CLI is not present on PATH.')
        status = subprocess.run([self.exe, 'login', 'status'], capture_output=True)
        if status.returncode:
            raise RuntimeError('Codex CLI authentication is required. Run codex login in your terminal.')

    def complete(self, prompt):
        with tempfile.TemporaryDirectory(prefix='inference-', dir=WORKSPACE / '.course-tools') as work:
            schema = Path(work) / 'decision.json'
            schema.write_text(json.dumps(FORMAT), encoding='utf-8')
            command = [self.exe, 'exec', '--json', '--ephemeral', '--skip-git-repo-check',
                       '--ignore-user-config', '--sandbox', 'read-only', '--cd', work,
                       '--model', self.name, '-c', 'model_reasoning_effort="high"',
                       '--output-schema', str(schema), '-']
            guard = 'Return only the requested JSON directly. Use no tools, files, shell, or external information.\n'
            run = subprocess.run(command, input=guard + prompt, text=True, encoding='utf-8',
                                 errors='replace', capture_output=True, timeout=240)
        events = []
        for line in run.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        if run.returncode:
            tail = (run.stderr or run.stdout)[-1500:]
            raise RuntimeError(f'Codex exited with status {run.returncode}: {tail}')
        items = [e['item'] for e in events if e.get('type') == 'item.completed']
        unexpected = [i.get('type') for i in items
                      if i.get('type') not in ('agent_message', 'reasoning', 'error')]
        if unexpected:
            raise RuntimeError(f'Unexpected tool activity in a model-only trial: {unexpected}')
        turn = next((e for e in reversed(events) if e.get('type') == 'turn.completed'), {})
        texts = [i.get('text', '') for i in items if i.get('type') == 'agent_message']
        usage = turn.get('usage', {})
        if not turn or not texts:
            errors = [i.get('message') or i.get('text') for i in items if i.get('type') == 'error']
            raise RuntimeError(f'Codex did not produce a complete inference: {errors}')
        return dict(text=texts[-1] if texts else '', finish=turn.get('type'),
                    usage=require_usage(usage, 'input_tokens', 'output_tokens', usage.get('cached_input_tokens', 0)))
