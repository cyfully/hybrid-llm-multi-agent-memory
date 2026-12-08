"""Wait for the verified model if requested, then run the remaining local comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from backends import QWEN, WORKSPACE
from download_qwen import FILE, SIZE


def launch(server, weights, port, device, cpu_moe, parallel, log):
    arguments = [str(server), '--model', str(weights), '--alias', QWEN, '--host', '127.0.0.1',
                 '--port', str(port), '--device', device, '--n-gpu-layers', '99',
                 '--n-cpu-moe', str(cpu_moe), '--override-tensor', 'per_layer_token_embd=CPU',
                 '--parallel', str(parallel), '--ctx-size', str(4096 * parallel), '--no-warmup',
                 '--cache-ram', '0', '--reasoning', 'off']
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    return subprocess.Popen(arguments, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)


def wait_for_server(process, port):
    for _ in range(150):
        if process.poll() is not None:
            return False
        try:
            with urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                return response.status == 200
        except (OSError, URLError):
            time.sleep(2)
    return False


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


def run(args):
    tools = WORKSPACE / '.course-tools'
    tools.mkdir(exist_ok=True)
    if not args.server.is_file():
        raise RuntimeError(f'Local inference server not found: {args.server}')
    weights = WORKSPACE / 'models' / FILE
    if args.wait:
        deadline = time.monotonic() + args.wait * 3600
        while not weights.exists() and time.monotonic() < deadline:
            time.sleep(15)
    if not weights.exists() or weights.stat().st_size != SIZE:
        raise RuntimeError('The verified Qwen4 weight file is not yet available.')
    log_path = tools / 'qwen-server.log'
    with log_path.open('wb') as log:
        for layers, parallel in [(10, 3), (20, 2), (40, 1)]:
            process = launch(args.server, weights, args.port, args.device, layers, parallel, log)
            if wait_for_server(process, args.port):
                break
            stop(process)
            print(f'Qwen4 did not start with {layers} CPU expert layers. Retrying a smaller VRAM profile.', flush=True)
        else:
            raise RuntimeError(f'Qwen4 failed to start. See {log_path}.')
        try:
            print(f'Qwen4 is ready at localhost:{args.port}. Running actual model comparisons.', flush=True)

            def trial(mode):
                return subprocess.run([sys.executable, '-u', str(WORKSPACE / 'experiment.py'),
                                       '--mode', mode, '--jobs', str(parallel), '--output', str(args.results),
                                       '--local-url', f'http://127.0.0.1:{args.port}/v1',
                                       '--large-backend', args.large_backend], cwd=WORKSPACE).returncode

            with ThreadPoolExecutor(2) as pool:
                tasks = {pool.submit(trial, mode): mode for mode in ('small', 'hybrid')}
                failed = [tasks[task] for task in as_completed(tasks) if task.result()]
            subprocess.run([sys.executable, str(WORKSPACE / 'report.py'), '--results', str(args.results),
                            '--output', str(args.deliverables)], cwd=WORKSPACE, check=True)
            if failed:
                raise RuntimeError(f'Incomplete experiments: {", ".join(failed)}.')
        finally:
            stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', type=float, default=0, help='Hours to wait for a running verified download')
    parser.add_argument('--server', type=Path, default=WORKSPACE / '.course-tools/llama/runtime/llama-server.exe')
    parser.add_argument('--device', default='Vulkan0')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--results', type=Path, default=WORKSPACE / 'results')
    parser.add_argument('--deliverables', type=Path, default=WORKSPACE / 'deliverables')
    parser.add_argument('--large-backend', choices=('responses', 'codex'), default='codex')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
