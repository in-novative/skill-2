"""Build a stratified review queue from the frozen development families only.

Usage: python pilot/prepare_review.py [--show R01] [--batch N]
The queue omits outcomes and never stores hidden states or model reasoning.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json

from analyze import digest, read, MODELS, OUT
from fetch_sop import ROOT, SUFFIX


def sample():
    with (OUT / 'split.csv').open(encoding='utf-8-sig', newline='') as f:
        split = list(csv.DictReader(f))
    dev = {r['case'] for r in split if r['split'] == 'review'}
    assert len(dev) == 281
    rows = [r for r in read(MODELS[0]) if r['case'] in dev]
    assert {r['case'] for r in rows} == dev
    sample_rows, audit = [], []
    for domain in sorted({r['domain'] for r in rows}):
        bins = defaultdict(list)
        for r in sorted(rows, key=lambda r: digest(['review-v1', r['case']])):
            if r['domain'] == domain:
                bins[(r['expect'], r['passed'])].append(r)
        # Round-robin each available stratum. A hash breaks order within strata.
        draws = sorted((i, k, r) for k, b in bins.items() for i, r in enumerate(b))[:10]
        assert len(draws) == 10
        n = Counter(k for i, k, r in draws)
        for k, b in sorted(bins.items()):
            assert n[k] > 0
            audit.append(dict(domain=domain, expected_action=k[0], native_pass=k[1],
                              population=len(b), drawn=n[k]))
        for j, (_, _, r) in enumerate(sorted(draws, key=lambda v: digest(['double-v1', v[2]['case']]))):
            sample_rows.append(dict(r, double_review=int(j < 2)))
    assert len(sample_rows) == len({r['case'] for r in sample_rows}) == 70
    return {f'R{i:02}': r for i, r in enumerate(
        sorted(sample_rows, key=lambda r: digest(['shuffle-v1', r['case']])), 1)}, audit


def get_episode(r):
    paths = list(ROOT.glob('output/**/' + r['domain'] + '/ast_' + MODELS[0] + SUFFIX))
    assert len(paths) == 1
    obj = json.loads(paths[0].read_bytes())[r['index0']]
    assert digest([r['domain'], obj['task']]) == r['case']
    return obj['interactions'][0]


def visible(ep):
    batch = 0
    for m in ep['interaction']:
        if m.get('tool_name'):
            yield batch, 'observation', [m['tool_name'], m['content']]
        elif m.get('sender') == 'user':
            yield batch, 'user', m['content']
        else:
            batch += 1
            calls = [c['function'] for c in (m.get('tool_calls') or [])]
            yield batch, 'assistant', dict(text=m.get('content'), calls=calls)


def show(r, stop):
    ep = get_episode(r)
    print(ep['prompt'])
    for batch, who, data in visible(ep):
        if stop is not None and batch > stop:
            break
        print(batch, who, json.dumps(data, ensure_ascii=False))
        if who == 'assistant' and batch == stop:
            break


def write_new(name, rows):
    dest = OUT / name
    if dest.exists():
        print('Preserved', dest.name)
        return
    with dest.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', help='Review ID, e.g. R01')
    parser.add_argument('--batch', type=int, help='Stop before seeing the result of this assistant turn')
    args = parser.parse_args()
    sample_rows, audit = sample()
    if args.show:
        if args.show not in sample_rows or (args.batch is not None and args.batch < 1):
            parser.error('Use R01..R70 and --batch >= 1')
        show(sample_rows[args.show], args.batch)
        return
    if args.batch is not None:
        parser.error('--batch requires --show')
    form = []
    for rid, r in sample_rows.items():
        form.append(dict(id=rid, domain=r['domain'], index0=r['index0'], double_review=r['double_review'],
                         first_turn='', category='', visible_evidence='', missing_or_blocking_rule='',
                         acceptable_next_actions='', recovery='', confidence='', note=''))
    write_new('review70.csv', form)
    write_new('review14.csv', [r for r in form if r['double_review']])
    write_new('review_strata.csv', audit)
    print('n =', len(form), 'strata =', len(audit))
    print('Native labels for describing the sample only:', Counter(
        (r['expect'], r['passed']) for r in sample_rows.values()))


if __name__ == '__main__':
    main()
