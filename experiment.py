"""Run real model comparisons and persist independent scoring and full case traces."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

from backends import Codex, GPT, QWEN, Qwen, Responses, WORKSPACE
from cases import PATH
from protocol import Calendar, SLOTS, digest, expected, parse, prompt, routing

MODES = ('small', 'large', 'hybrid')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    stage.replace(path)


def call(backend, message, role):
    start = time.perf_counter()
    output = backend.complete(message)
    answer, confidence = parse(output['text'])
    return dict(role=role, model=backend.name, provider=backend.kind,
                prompt=message, answer=answer, confidence=confidence,
                latency_s=round(time.perf_counter() - start, 3), **output)


def run_case(case, mode, small, large):
    observed = Calendar(set(case['initial_grant']))
    oracle = Calendar(set(case['initial_grant']))
    steps = []
    for number, event in enumerate(case['events'], 1):
        observed.apply(event)
        oracle.apply(event)
        before = observed.view()
        role = 'auditor' if 'audit' in event else 'planner'
        primary = large if mode == 'large' else small
        calls = [call(primary, prompt(case, event, steps, observed, mode), role)]
        first = calls[0]
        reasons = routing(observed, event, first['answer'], first['confidence']) if mode == 'hybrid' else []
        answer = first['answer']
        reviewed = False
        rejected_review = False
        if reasons:
            review_event = {k: v for k, v in event.items() if k != 'note'}
            reviewer = call(large, prompt(case, review_event, steps, observed, mode, review=True), 'reviewer')
            calls.append(reviewer)
            rejected_review = bool(observed.issues(event, reviewer['answer']))
            if not rejected_review:
                answer = reviewer['answer']
                reviewed = True
        issues = observed.issues(event, answer)
        rollback = mode == 'hybrid' and bool(issues)
        if rollback:
            answer = None
        observed.commit(event, answer)
        truth = expected(oracle, event)
        oracle.commit(event, truth)
        # Independent state is never passed to a model or to the router.
        mem = sum(observed.occupied.get(s) == oracle.occupied.get(s) for s in SLOTS)
        steps.append(dict(round=number, event=event, answer=answer, expected=truth,
                          correct=answer == truth, before=before, after=observed.view(),
                          oracle_after=oracle.view(), matching_slots=mem, reasons=reasons,
                          issues=issues, rolled_back=rollback, used_review=reviewed,
                          rejected_review=rejected_review, calls=calls))
    return dict(id=case['id'], family=case['family'], steps=steps,
                success=all(s['correct'] for s in steps) and steps[-1]['matching_slots'] == len(SLOTS))


def metrics(cases):
    steps = [step for case in cases for step in case['steps']]
    calls = [entry for step in steps for entry in step['calls']]
    large = [entry for entry in calls if entry['model'] == GPT]
    input_tokens = sum(c['usage']['input'] for c in calls)
    output_tokens = sum(c['usage']['output'] for c in calls)
    cached = sum(c['usage']['cached'] for c in large)
    large_input = sum(c['usage']['input'] for c in large)
    large_output = sum(c['usage']['output'] for c in large)
    cost = ((large_input - cached) * 2 + cached * 0.10 + large_output * 10) / 1_000_000
    return dict(cases=len(cases), rounds=len(steps), successful=sum(c['success'] for c in cases),
                task_success=sum(c['success'] for c in cases) / len(cases),
                round_accuracy=sum(s['correct'] for s in steps) / len(steps),
                audit_accuracy=sum(s['correct'] for s in steps if 'audit' in s['event']) /
                               sum('audit' in s['event'] for s in steps),
                memory_consistency=sum(s['matching_slots'] for s in steps) / (len(SLOTS) * len(steps)),
                input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=input_tokens + output_tokens,
                calls=len(calls), large_calls=len(large), large_call_ratio=len(large) / len(calls),
                large_input_tokens=large_input, large_output_tokens=large_output, cached_large_input_tokens=cached,
                usd_equivalent=round(cost, 6), rollback_count=sum(s['rolled_back'] for s in steps),
                constraint_violations=sum(bool(s['issues']) and not s['rolled_back'] for s in steps),
                total_request_seconds=round(sum(c['latency_s'] for c in calls), 2))


def run(args):
    data = json.loads(PATH.read_text(encoding='utf-8'))
    names = set(args.case or [case['id'] for case in data])
    cases = [case for case in data if case['id'] in names]
    if len(cases) != len(names):
        raise ValueError('Unknown case ID.')
    modes = MODES if args.mode == 'all' else (args.mode,)
    small = Qwen(args.local_url) if any(m != 'large' for m in modes) else None
    if small:
        small.preflight()
    large = None
    if any(m != 'small' for m in modes):
        (WORKSPACE / '.course-tools').mkdir(exist_ok=True)
        large = Codex() if args.large_backend == 'codex' else Responses(args.key_env)
    signature = dict(dataset_sha256=digest(data), mode=args.mode, qwen=QWEN if small else None,
                     large=GPT if large else None, cloud_backend=large.kind if large else None,
                     reasoning_effort='high' if large else None, schema_version=1,
                     source_sha256=digest([(WORKSPACE / p).read_text(encoding='utf-8') for p in
                                           ('experiment.py', 'protocol.py', 'backends.py')]))
    for mode in modes:
        path = args.output / mode / 'trace.json'
        manifest = {k: v for k, v in signature.items() if k != 'mode'}
        manifest.update(mode=mode, qwen=QWEN if mode != 'large' else None,
                        large=GPT if mode != 'small' else None,
                        cloud_backend=signature['cloud_backend'] if mode != 'small' else None,
                        reasoning_effort='high' if mode != 'small' else None)
        state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(manifest=manifest, cases=[])
        if state['manifest'] != manifest:
            raise RuntimeError(f'Trace configuration changed. Use a fresh output directory: {path}')
        done = {case['id'] for case in state['cases']}
        remaining = [case for case in cases if case['id'] not in done]
        failures = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(run_case, case, mode, small, large): case for case in remaining}
            for future in as_completed(pending):
                case = pending[future]
                try:
                    state['cases'].append(future.result())
                except Exception as exc:
                    failures.append(case['id'])
                    print(f'{mode}/{case["id"]}: {exc}', flush=True)
                    continue
                state['cases'].sort(key=lambda record: record['id'])
                state['metrics'] = metrics(state['cases'])
                save(path, state)
                print(f'{mode}/{case["id"]}: {len(state["cases"])}/{len(data)} cases saved', flush=True)
        if failures:
            raise RuntimeError(f'{mode} did not finish: {", ".join(failures)}. Rerun to resume completed cases.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    parser.add_argument('--case', nargs='+', help='Optional subset of case IDs')
    parser.add_argument('--output', type=Path, default=WORKSPACE / 'results')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--local-url', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--large-backend', choices=('responses', 'codex'), default='codex')
    parser.add_argument('--key-env', default='OPENAI_API_KEY')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
