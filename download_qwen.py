"""Resume verified range downloads of the pinned text-only Qwen4 GGUF."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import time

FILE = 'Qwen4-35B-A3B-IQ1_S.gguf'
SIZE = 21_271_219_808
SHA256 = '70b35b36ea104d55e8cd64f435f6c70dc7a814a33120cc1c8ddb56367558e17b'
REPO = 'Xylolabs/Qwen4-35B-A3B-GGUF'
REVISION = '931ab4402779a6bbf8b57970a3c915a266f8544b'
CHUNK = 64 * 1024 ** 2


def checksum(path):
    hasher = sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 * 1024 ** 2):
            hasher.update(block)
    return hasher.hexdigest()


def download(index, folder, base):
    start = index * CHUNK
    end = min(start + CHUNK, SIZE) - 1
    target = folder / f'{index:04d}.part'
    if target.exists() and target.stat().st_size == end - start + 1:
        return target
    url = f'{base}/{REPO}/resolve/{REVISION}/{FILE}?segment={index}'
    for attempt in range(4):
        done = target.stat().st_size if target.exists() else 0
        staging = target.with_suffix('.incoming')
        proc = subprocess.run(['curl.exe', '-fsSL', '--connect-timeout', '15', '--max-time', '240',
                               '--range', f'{start + done}-{end}', '--output', str(staging),
                               '--write-out', '%{http_code}', url], capture_output=True, text=True)
        staging_size = staging.stat().st_size if staging.exists() else 0
        if proc.stdout == '206' and done + staging_size <= end - start + 1:
            if staging_size:
                with target.open('ab') as out, staging.open('rb') as source:
                    shutil.copyfileobj(source, out, 1024 ** 2)
            if target.exists() and target.stat().st_size == end - start + 1:
                staging.unlink(missing_ok=True)
                return target
        staging.unlink(missing_ok=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f'Range {index} incomplete: HTTP {proc.stdout}, {proc.stderr.strip()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--base', default='https://hf-mirror.com')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / 'models'
    folder.mkdir(exist_ok=True)
    final = folder / FILE
    if final.exists():
        if final.stat().st_size == SIZE and checksum(final) == SHA256:
            print(f'Verified existing {final}', flush=True)
            return
        raise RuntimeError(f'Existing file has the wrong size or hash: {final}')
    parts = folder / '.chunks'
    parts.mkdir(exist_ok=True)
    count = (SIZE + CHUNK - 1) // CHUNK
    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(download, index, parts, args.base.rstrip('/')) for index in range(count)]
        for i, task in enumerate(as_completed(futures), 1):
            try:
                task.result()
            except RuntimeError as exc:
                errors.append(str(exc))
                print(exc, flush=True)
            if i % 8 == 0 or i == count:
                print(f'Verified chunk lengths: {i - len(errors)}/{count}', flush=True)
    if errors:
        raise RuntimeError('Some ranges failed. Run the same command again to resume.')
    staging = folder / (FILE + '.part')
    hasher = sha256()
    with staging.open('wb') as output:
        for index in range(count):
            with (parts / f'{index:04d}.part').open('rb') as source:
                while block := source.read(8 * 1024 ** 2):
                    output.write(block)
                    hasher.update(block)
    if staging.stat().st_size != SIZE or hasher.hexdigest() != SHA256:
        raise RuntimeError(f'Model integrity check failed: {hasher.hexdigest()}')
    staging.replace(final)
    for index in range(count):
        (parts / f'{index:04d}.part').unlink()
    parts.rmdir()
    print(f'Verified {final} ({SIZE} bytes, SHA-256 {SHA256})', flush=True)


if __name__ == '__main__':
    main()
