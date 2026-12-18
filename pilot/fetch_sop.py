"""Fetch pinned data and scoring source for review only. No upstream code is run."""
from pathlib import Path
import urllib.request as net
from http.client import IncompleteRead
import hashlib, json, sys, time, base64
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent / 'source'
SHA = '8790ed7406acbd22270f90bd1c4038de3fc5db8f'
REPO = 'Leezekun/SOPBench'
RAW = 'https://raw.githubusercontent.com/' + REPO + '/' + SHA + '/'
SUFFIX = '-mode_fc-dep_full-fmt_structured-tool_full-shuffle_False.json'

def download(url,blob=None):
    for i in range(5):
        try:
            via_api=blob and i in [1,3]
            endpoint=f'https://api.github.com/repos/{REPO}/git/blobs/{blob}' if via_api else url
            with net.urlopen(endpoint,timeout=40) as stream:
                data=stream.read()
                return base64.b64decode(json.loads(data)['content']) if via_api else data
        except (OSError, KeyError, ValueError, IncompleteRead) as exc:
            if i==4: raise
            print('Retry download',url.rsplit('/',1)[-1],str(exc)[:45],flush=True)
            time.sleep(2+i)

def fetch(name):
    item=files[name]
    path=ROOT / name
    if not path.resolve().is_relative_to(ROOT.resolve()): raise ValueError(name)
    data=path.read_bytes() if path.exists() else download(RAW + name,item['sha'])
    header=f'blob {len(data)}'.encode()+bytes(1)
    if hashlib.sha1(header+data).hexdigest()!=item['sha']: raise ValueError(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(len(data),name,flush=True)

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    meta=ROOT / 'tree.json'
    if not meta.exists():
        tree=download(f'https://api.github.com/repos/{REPO}/git/trees/{SHA}?recursive=1')
        if json.loads(tree)['sha']!=SHA: raise ValueError('Wrong tree')
        meta.write_bytes(tree)
    d=json.loads(meta.read_bytes())
    if d['sha']!=SHA or d.get("truncated"): raise ValueError('Invalid file list')
    files={v['path']:v for v in d['tree'] if v['type']=='blob'}
    chosen=[k for k in files if k.startswith('output/') and k.endswith(SUFFIX) and k.split('/')[-1].startswith('ast_')]
    names=sorted({k.split('/')[-1][4:-len(SUFFIX)] for k in chosen})
    for model in names:
        batch=[k for k in chosen if k.split('/')[-1]=='ast_'+model+SUFFIX]
        print(model,len(batch),sum(files[k]['size'] for k in batch))
    models=sys.argv[1:] or ['qwen3.5-4b','qwen3.5-2b']
    if set(models)-set(names): print('Model absent:',set(models)-set(names))
    tasks=[p for p in ('README.md','LICENSE','DATA_LICENSE','env/evaluator.py','env/dep_eval.py','run_evaluation.py') if p in files]
    tasks+=[k for k in chosen if k.split('/')[-1][4:-len(SUFFIX)] in models]
    failed=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={k:pool.submit(fetch,k) for k in tasks}
        for k,f in futures.items():
            try: f.result()
            except Exception as e: failed.append((k,str(e)))
    if failed: raise SystemExit(str(failed))
