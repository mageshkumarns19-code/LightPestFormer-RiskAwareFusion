from pathlib import Path
import csv,json,math,statistics,hashlib
ROOT=Path(__file__).resolve().parent.parent
P=ROOT/'results/tables'
def read(p): return list(csv.DictReader(p.open(encoding='utf-8')))
def near(a,b): return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-10)
rows=read(P/'per_run_metrics_with_derived_rates.csv')
assert len(rows)==288 and len({(r['dataset'],r['run'],r['method']) for r in rows})==288
datasets={'INSECT204':7946,'IP102':4374}
for ds,n in datasets.items():
    rr=[r for r in rows if r['dataset']==ds]
    assert len(rr)==144 and len({r['method'] for r in rr})==24 and len({r['run'] for r in rr})==6
    for r in rr:
        assert int(float(r['n']))==n
        if r['corrections'] and r['corruptions']:
            assert near(r['gain'],(float(r['corrections'])-float(r['corruptions']))/n),r
            assert near(r['corruption_rate'],float(r['corruptions'])/n),r
for a in read(P/'aggregate_all_six.csv'):
    rr=[r for r in rows if r['dataset']==a['dataset'] and r['method']==a['method']]
    assert len(rr)==6
    assert near(a['gain_mean'],statistics.mean(float(r['gain']) for r in rr)),a
    assert near(a['top1_mean'],statistics.mean(float(r['top1']) for r in rr)),a
fold=read(ROOT/'results/figure_data/Figure_7_fold_counts.csv')
assert len(fold)==60 and len({(r['dataset'],r['run'],r['fold']) for r in fold})==60
for r in fold: assert near(r['rate'],float(r['corruptions'])/float(r['n']))
assert {d:sum(float(r['rate'])>0.005 for r in fold if r['dataset']==d) for d in datasets}=={'INSECT204':12,'IP102':9}
screen=json.loads((P/'phase4i_summary.json').read_text())
assert not screen['screen_pass'] and not screen['method_frozen'] and not screen['benchmark_approved']
for r in json.loads((ROOT/'results/report_provenance.json').read_text()):
    assert hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256'],r['path']
print('PASS: 288 unique run/method rows; 12 runs; 24 methods per dataset; aggregate means; 60 fold counts; failed screen retained; copied report hashes.')
