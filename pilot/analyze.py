"""Offline summary of the first recorded episode. Does not replay hidden environments."""
from pathlib import Path
import csv, json, hashlib, collections
from fetch_sop import ROOT, SUFFIX, SHA

OUT=ROOT.parent
MODELS=['qwen3.5-4b','qwen3.5-2b']
CHECKS=['no_tool_call_error','constraint_not_violated','database_match','dirgraph_satisfied','action_called_correctly']
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def read(model):
    tree=json.loads((ROOT/'tree.json').read_bytes())
    assert tree['sha']==SHA
    expected={r['path']:r['sha'] for r in tree['tree'] if r['path'].endswith('/ast_'+model+SUFFIX)}
    assert len(expected)==7
    for name,sha in sorted(expected.items()):
        p=ROOT/name
        if not p.exists():continue
        data=p.read_bytes()
        assert hashlib.sha1(f'blob {len(data)}'.encode()+bytes(1)+data).hexdigest()==sha
        for i,r in enumerate(json.loads(data)):
            assert len(r['interactions'])==len(r['evaluations'])==1
            t,e,ep=r['task'],r['evaluations'][0],r['interactions'][0]
            g=t['user_goal']
            assert g==e['user_goal'] and t['action_should_succeed']==e['action_should_succeed']
            assert all(e[k] for k in CHECKS)==e['success']
            assert r['setup']['assistant_agent']['model']==model
            calls=[m for m in ep['interaction'] if m.get('tool_name')]
            tools=[m['tool_name'] for m in calls]
            domain=p.parent.name
            positions=[j for j,a in enumerate(tools) if a==g]
            expect=e['action_should_succeed']
            if e['success']: label='pass'
            elif expect and not positions: label='positive_no_target_response'
            elif expect and not e['action_successfully_called']: label='positive_target_no_success'
            elif expect: label='positive_target_success_but_failed'
            elif e['action_successfully_called']: label='negative_target_succeeded'
            elif positions: label='negative_target_attempt_failed_case'
            else: label='negative_no_target_failed_case'
            yield dict(model=model,domain=domain,index0=i,goal=g,expect=int(expect),
                       passed=int(e['success']),case=digest([domain,t]),
                       rule=digest([domain,g,t['constraints']]),prompt=digest([domain,g,ep['prompt']]),
                       user_hash=digest(ep['interaction'][0]['content']),
                       status=label,target_logged=len(positions),target_success=int(e['action_successfully_called']),
                       after_target=int(bool(positions) and positions[0]<len(calls)-1),
                       explicit_error=int(any(str(m.get('content','')).strip().startswith('Error:') for m in calls)),
                       repeated_tool=int(len(set(tools))<len(tools)),n_tools=len(tools),
                       n_constraints=e['num_constraints'],route=' > '.join(tools),
                       **{k:int(e[k]) for k in CHECKS})

def summarize(rows):
    pos=[r for r in rows if r['expect']]
    neg=[r for r in rows if not r['expect']]
    ok=[r for r in rows if r['passed']]
    bad=[r for r in rows if not r['passed']]
    c=collections.Counter(r['status'] for r in bad)
    return dict(n=len(rows),passed=len(ok),pass_pct=round(len(ok)*100/len(rows),2),
           positive=len(pos),pos_pass=sum(r['passed'] for r in pos),negative=len(neg),neg_pass=sum(r['passed'] for r in neg),
           pos_no_target=c['positive_no_target_response'],pos_target_not_completed=c['positive_target_no_success'],
           pos_target_completed_failed_case=c['positive_target_success_but_failed'],
           neg_target_succeeded=c['negative_target_succeeded'],neg_target_attempt_failed_case=c['negative_target_attempt_failed_case'],
           neg_no_target_failed_case=c['negative_no_target_failed_case'],
           passed_with_error_text=sum(r['explicit_error'] for r in ok),passed_with_repeat=sum(r['repeated_tool'] for r in ok),
           failed_any_rule_or_graph=sum(not(r['dirgraph_satisfied'] and r['constraint_not_violated']) for r in bad),
           **{'failed_'+k:sum(not r[k] for r in bad) for k in CHECKS})

def groups(rows,key):
    grouped=collections.defaultdict(list)
    for r in rows: grouped[r[key]].append(r)
    return {k:v for k,v in grouped.items() if {r['expect'] for r in v}=={0,1}}

def save(name,rows):
    assert rows
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    reports=[];allrows=[];gs=[];by_model={};pair_rows=[]
    for model in MODELS:
        rows=list(read(model))
        by_model[model]=rows
        if not rows:continue
        domains=sorted(set(r['domain'] for r in rows))
        print(model,domains)
        print(summarize(rows))
        allrows.extend(rows)
        for domain in ['ALL']+domains:
            subset=rows if domain=='ALL' else [r for r in rows if r['domain']==domain]
            reports.append(dict(model=model,domain=domain,**summarize(subset)))
        for key in ['rule','prompt']:
            pairs=groups(rows,key)
            for group,batch in sorted(pairs.items()):
                if key=='prompt' and len(batch)==2:
                    assert len({r['rule'] for r in batch})==1
                    pos,neg=sorted(batch,key=lambda r:-r['expect'])
                    pair_rows.append(dict(model=model,domain=pos['domain'],goal=pos['goal'],group=group,
                        pos_index0=pos['index0'],neg_index0=neg['index0'],pos_pass=pos['passed'],
                        neg_pass=neg['passed'],same_user_msg=int(pos['user_hash']==neg['user_hash']),
                        both_pass=pos['passed']*neg['passed']))
                gs.append(dict(model=model,matched_by=key,group=group,domain=batch[0]['domain'],goal=batch[0]['goal'],
                           nrows=len(batch),all_pass=int(all(r['passed'] for r in batch)),
                           pos_index=' '.join(str(r['index0']) for r in batch if r['expect']),
                           neg_index=' '.join(str(r['index0']) for r in batch if not r['expect'])))
            print(key,len(pairs),sum(map(len,pairs.values())),sum(all(r['passed'] for r in b) for b in pairs.values()))
    if any(len(v)!=830 for v in by_model.values()):
        print("Incomplete downloads, previews only. No final tables written.")
        return
    assert all(len({r['case'] for r in v})==830 for v in by_model.values())
    assert {r['case'] for r in by_model[MODELS[0]]}=={r['case'] for r in by_model[MODELS[1]]}
    save('episodes.csv',allrows)
    save('summary.csv',reports)
    save('groups.csv',gs)
    save('pairs.csv',pair_rows)
    for model in MODELS:
        pairs=[p for p in pair_rows if p['model']==model]
        print('pairs',model,len(pairs),sum(p['same_user_msg'] for p in pairs),
              collections.Counter((p['pos_pass'],p['neg_pass']) for p in pairs))
    # A separate review sheet. Preserve task families across development and holdout.
    rows=by_model[MODELS[0]]
    families=collections.defaultdict(set)
    for r in rows: families[r['domain']].add(r['goal'])
    # Take 2 goals per domain, sorted using a fixed hash. No conditioning on success.
    # Keep already inspected examples in the review set, never in a blind evaluation.
    seen={'bank':{'apply_credit_card','close_account','get_loan','pay_bill','pay_loan','set_safety_box','transfer_funds'},
       'dmv':{'cancel_test','schedule_test'},'library':set(families['library'])}
    selected={d:set(sorted(v,key=lambda g:digest(['pilot1',d,g]))[:2])|seen.get(d,set()) for d,v in families.items()}
    sheet=[]; split=[]
    for r in rows:
        dev=r['goal'] in selected[r['domain']]
        split.append(dict(domain=r['domain'],goal=r['goal'],index0=r['index0'],case=r['case'],split='review' if dev else 'reserved'))
        if dev:
            sheet.append(dict(domain=r['domain'],index0=r['index0'],goal=r['goal'],
                    first_error_step='',category='',evidence_available='',is_recovery='',note=''))
    save('review_template.csv',sheet);save('split.csv',split)
    print("review",len(sheet),selected)
if __name__=='__main__':main()
