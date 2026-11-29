"""Load the intermediate package in a fresh directory/process with no repo or labels."""
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from common import write_json, validate_commit


def main():
    release = Path(__file__).resolve().parents[1]
    package = release/'intermediate/k16_16d/commit'
    code = '''
import importlib.util,json,pathlib,socket,sys,torch
torch.set_num_threads(2)
p=pathlib.Path('commit').resolve()
spec=importlib.util.spec_from_file_location('isolated_submission',p/'network.py',submodule_search_locations=[str(p)])
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
models=[]
for k in range(3):
 conf=json.loads((p/f'conf/Model_{k}.json').read_text())
 model=getattr(module,conf['model'])(conf)
 model.load_state_dict(torch.load(p/f'model/Model_{k}.pth',weights_only=True,map_location='cpu'))
 models.append(model.eval())
def guard(event,args):
 if event in {'socket.connect','socket.getaddrinfo'}:raise RuntimeError('Unexpected network access')
 if event=='open' and args and isinstance(args[0],(str,bytes)):
  path=str(args[0]).replace('\\\\','/').lower()
  if 'public.parquet' in path or 'day_' in path or 'local_runs' in path:raise RuntimeError('Unexpected dataset/cache access')
sys.addaudithook(guard)
torch.manual_seed(18);x=torch.randn(10,50,100)
def run():
 for model in models:model.reset()
 with torch.inference_mode():
  values=torch.stack([torch.cat([m.predict(t.clone()) for m in models],1) for t in x])
 if values.shape!=(10,50,3) or not torch.isfinite(values).all():raise ValueError('Invalid output')
 return values
a,b=run(),run()
if not torch.equal(a,b):raise ValueError('Reset not deterministic')
print(json.dumps(dict(status='PASS',device='cpu',ticks=10,shape=list(a.shape),reset_exact=True,network_access=False,dataset_or_cache_access=False)))
'''
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)/'commit'
        shutil.copytree(package, target, ignore=shutil.ignore_patterns('__pycache__'))
        env = dict(os.environ, PYTHONPATH='', PYTHONIOENCODING='utf-8')
        result = subprocess.run([sys.executable, '-I', '-c', code], cwd=temp, env=env,
                                check=True, capture_output=True, text=True, timeout=90)
    evidence = json.loads(result.stdout)
    evidence['submission_file_sha256'] = validate_commit(package)
    evidence['scope'] = 'Fresh isolated directory/process, existing installed environment; not a separately installed clean environment.'
    evidence['final_best_model_validated'] = False
    write_json(release/'results/k16_isolated_loading.json', evidence)
    print(result.stdout)


if __name__ == '__main__':
    main()
