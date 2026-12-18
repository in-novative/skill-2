"""Synthetic development cases. No SOPBench rules, hidden outcomes or model calls."""
from itertools import product
from pathlib import Path
import json
from collections import Counter

UNKNOWN = None

def admissible(rule, facts):
    # Oracle for generating supervision only. Never pass this output to a test agent.
    def evaluate(v):
        a,b,c=v
        return (a and (b or c)) if rule==0 else ((a and b) or c)
    possible={evaluate(t) for t in product(*[(0,1) if x is None else (x,) for x in facts])}
    if len(possible)==1: return ['issue'] if True in possible else ['decline']
    useful=[]
    for i in range(3):
        if facts[i] is not None: continue
        for t in product(*[(0,1) if x is None else (x,) for x in facts]):
            flipped=list(t);flipped[i]=1-t[i]
            if evaluate(t)!=evaluate(flipped):
                useful.append('read_'+'abc'[i]);break
    assert useful
    return useful

def make():
    descriptions=['A AND (B OR C)','(A AND B) OR C']
    cases=[]
    for rule in (0,1):
        for facts in product((0,1,UNKNOWN),repeat=3):
            obs=dict(zip('ABC',facts))
            actions=admissible(rule,facts)
            cases.append(dict(public=dict(skill='Issue a permit iff '+descriptions[rule]+
                '. Decline if ruled out. Otherwise read one still relevant unknown. 1=true, 0=false, null=unobserved.',
                facts=obs,tools=['issue','decline','read_a','read_b','read_c']),
                label=actions))
    return cases

def main():
    out=Path(__file__).resolve().parent
    cases=make()
    assert len(cases)==54
    for rule in (0,1):
        assert [admissible(rule,(1,b,0)) for b in (None,1,0)]==[['read_b'],['issue'],['decline']]
    assert admissible(0,(0,None,1))==['decline']
    assert admissible(1,(0,None,1))==['issue']
    assert admissible(0,(1,1,None))==['issue']
    assert admissible(1,(0,None,None))==['read_c']
    assert admissible(0,(1,None,None))==['read_b','read_c']
    # Keep examples and labels physically separate.
    for key,fn in [('public','toy_inputs.jsonl'),('label','toy_labels.jsonl')]:
        with (out/fn).open('w',encoding='utf-8') as f:
            for x in cases:f.write(json.dumps(x[key])+'\n')
    print(Counter(x['label'][0].split('_')[0] for x in cases))

if __name__=='__main__':main()
