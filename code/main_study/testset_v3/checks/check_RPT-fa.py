# Checks candidates/RPT-fa.jsonl: JSON, ids, exact quotes, bundle references, requirement cover, counts.
import json, collections, os, sys
R = 'I:/Backups/RAG Paper/'
F = R + 'work/testset_v3/candidates/RPT-fa.jsonl'
TRAPS = 'near_duplicate version_change exception definition_bridge entity_bridge paraphrase_gap exact_token table_context unit_scale buried_detail scattered_list restated_or_restricted false_premise_near_miss'.split()
err = []; ids = set(); docs = {}; tc = collections.Counter(); tr = collections.Counter(); main = collections.Counter(); used = collections.Counter(); qs = set()
rows = [json.loads(l) for l in open(F, encoding='utf-8') if l.strip()]
for r in rows:
    i = r['id']
    if i in ids: err.append((i, 'dup id'))
    ids.add(i); tc[r['tier']] += 1
    if r['question'] in qs: err.append((i, 'dup question'))
    qs.add(r['question'])
    if not 1 <= len(r['traps']) <= 3 or any(t not in TRAPS for t in r['traps']): err.append((i, 'traps'))
    for t in r['traps']: tr[t] += 1
    if 'PENDING' in r['tier_reason'] or 'PLACEHOLDER' in r['tier_reason']: err.append((i, 'placeholder'))
    ev = {e['id']: e for e in r['evidence']}; req = {q['id'] for q in r['requirements']}
    if r['tier'] == 'AB':
        if ev or req or r['bundles']: err.append((i, 'AB must be empty'))
        if 'false_premise_near_miss' not in r['traps']: err.append((i, 'AB trap'))
        continue
    if 'false_premise_near_miss' in r['traps']: err.append((i, 'AB-only trap'))
    for e in ev.values():
        d = e['doc']
        if d not in docs:
            p = f'{R}corpus/extracted/{d}/'
            docs[d] = open(p + 'document.md', encoding='utf-8', newline='').read()
            if json.load(open(p + 'extract_status.json', encoding='utf-8')).get('complete') is not True: err.append((i, 'incomplete ' + d))
        if not e['quote'].strip() or e['quote'] not in docs[d]: err.append((i, e['id'], 'quote not exact'))
        if not set(e['supports']) <= req: err.append((i, e['id'], 'supports'))
    if not r['bundles']: err.append((i, 'no bundle'))
    for b in r['bundles']:
        if not set(b) <= set(ev): err.append((i, 'bundle ref')); continue
        if {s for x in b for s in ev[x]['supports']} != req: err.append((i, 'bundle does not cover requirements', b))
        n = len({ev[x]['doc'] for x in b})
        if r['tier'] == 'T3' and n < 2: err.append((i, 'T3 single doc'))
        if r['tier'] in ('T1', 'T2') and n > 1: err.append((i, 'multi doc'))
    c = collections.Counter(e['doc'] for e in ev.values())
    for d in c: used[d] += 1
    main[r['evidence'][0]['doc']] += 1
if tc != {'T1': 10, 'T2': 24, 'T3': 24, 'AB': 5}: err.append(('counts', dict(tc)))
for t in TRAPS:
    if tr[t] < 3: err.append(('trap <3', t, tr[t]))
print('rows', len(rows), dict(tc)); print(dict(tr)); print('docs used', len(used), 'max per doc', used.most_common(6)); print('ERRORS', len(err)); [print(e) for e in err]
if '-v' in sys.argv:
    for d, n in sorted(used.items()): print(n, d)
