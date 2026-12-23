"""Collect completed runs without training or replaying sensors."""
import csv
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
src = root/'output'/'fgo'
out = root/'reference'/'fgo'
out.mkdir(exist_ok=True)
suffix = {'B':'','C':'_field-delta','D':'_assoc-mixture','E':'_field-delta_assoc-mixture',
          'F':'_field-delta_gru71',**{k:'_field-delta_'+k for k in 'GHIJ'}}
rows = []
for start in ('warm','cold'):
    for method,end in suffix.items():
        for run in ('F9','FN','RN','C10','CN','RX','L3'):
            path = src/f'71_{start}_lag20_{run}{end}'/'summary.csv'
            if not path.exists():
                print('Missing',path.name,path.parent.name)
                continue
            with path.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    track = r.pop('method')
                    if track in ('live','delayed'):
                        rows.append(dict(seed=71,start=start,experiment=method,run=run,track=track,**r))
with (out/'by_run.csv').open('w',newline='',encoding='utf8') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for name in ('routes_all.csv','summary_all.csv','validation.csv','selection.json'):
    shutil.copyfile(src/'K_71_lags20'/name,out/('K_'+name))
