"""Validate candidates/LAW-en.jsonl. Run: py -3 check_LAW-en.py [--show]  (--show prints each bundle for rereading)."""
import json, sys, collections, pathlib
R = pathlib.Path(__file__).resolve().parents[3]
TRAPS = {'near_duplicate','version_change','exception','definition_bridge','entity_bridge','paraphrase_gap','exact_token','table_context','unit_scale','buried_detail','scattered_list','restated_or_restricted','false_premise_near_miss'}
FORMATS = {'single','list','comparison','series','explanation','abstain'}
KEYS = ['id','pool_id','language','domain','tier','traps','question','question_gloss_en','expected_answer','expected_answer_gloss_en','answer_format','requirements','evidence','bundles','tier_reason','why_interesting','source_group']
WANT = {'T1':10,'T2':24,'T3':24,'AB':5}
rows, err, docs, seenq = [], [], {}, set()
for n, l in enumerate(open(R/'work/testset_v3/candidates/LAW-en.jsonl', encoding='utf-8'), 1):
    try: rows.append(json.loads(l))
    except Exception as e: err.append(f'line {n}: bad JSON {e}')
ids = [r['id'] for r in rows]
if len(ids) != len(set(ids)): err.append('duplicate ids')
tier, trap, main, used = (collections.Counter() for _ in range(4))
for r in rows:
    i = r['id']; e = lambda m: err.append(f'{i}: {m}')
    if list(r) != KEYS: e('keys')
    if not i.startswith(f"V3-LAW-en-{r['tier']}-"): e('id/tier')
    if r['answer_format'] not in FORMATS: e('format')
    if not 1 <= len(r['traps']) <= 3 or set(r['traps']) - TRAPS or len(set(r['traps'])) != len(r['traps']): e('traps')
    if r['question'] in seenq: e('duplicate question')
    seenq.add(r['question'])
    tier[r['tier']] += 1; trap.update(r['traps']); main[r['source_group']] += 1
    if r['tier'] == 'AB':
        if r['requirements'] or r['evidence'] or r['bundles'] or r['answer_format'] != 'abstain' or 'false_premise_near_miss' not in r['traps']: e('AB fields')
        continue
    if 'false_premise_near_miss' in r['traps']: e('AB-only trap')
    ev = {x['id']: x for x in r['evidence']}; req = {x['id'] for x in r['requirements']}
    if len(ev) != len(r['evidence']): e('evidence ids')
    for x in ev.values():
        if x['doc'] not in docs: docs[x['doc']] = open(R/'corpus/extracted'/x['doc']/'document.md', encoding='utf-8').read()
        if not x['quote'].strip() or x['quote'] not in docs[x['doc']]: e(f"quote {x['id']} not in document")
        if not x['supports'] or set(x['supports']) - req: e(f"supports {x['id']}")
    used.update({x['doc'].split('/')[1] for x in ev.values()})
    if not r['bundles']: e('no bundle')
    for b in r['bundles']:
        if set(b) - set(ev): e('bundle reference'); continue
        if req - {s for y in b for s in ev[y]['supports']}: e('bundle misses a requirement')
        if r['tier'] == 'T3' and len({ev[y]['doc'] for y in b}) < 2: e('T3 bundle in one document')
    if r['tier'] != 'T3' and len({x['doc'] for x in ev.values()}) != 1: e('T1/T2 uses several documents')
    if '--show' in sys.argv:
        print('\n=====', i, '\nQ:', r['question'], '\nA:', r['expected_answer'])
        for x in r['requirements']: print('  ', x['id'], x['text'])
        for b in r['bundles']:
            print(' -- bundle')
            for y in b: print('   ', y, ev[y]['supports'], ev[y]['doc'].split('_')[2], '|', ev[y]['quote'])
if dict(tier) != WANT: err.append(f'tier counts {dict(tier)} want {WANT}')
print('rows', len(rows), dict(tier)); print('traps', dict(trap.most_common()))
print('under 3 uses:', sorted(t for t in TRAPS if trap[t] < 3))
print('main document', dict(main)); print('documents used by answerable questions', dict(used))
print('ERRORS' if err else 'ALL CHECKS PASS', *err, sep='\n')
