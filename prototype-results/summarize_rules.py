import json,collections
rows=[json.loads(l) for l in open(__import__('sys').argv[1])]
print(len(rows),'fits with a negative real root in the unit disk')
fx=[r for r in rows if 'oracle' in r['test']]
print('\nFIXTURE FITS')
for r in fx:
    print(f"{r['scalar']} n={r['n']} eps={r['eps']:.0e} rank={r['rank']} z={r['neg_roots'][0]:.2e} |w|/eps={r['neg_weights'][0]/r['eps']:.2g} "
          f"base {r['base']['terms']}t res/eps={r['base']['res']/r['eps']:.2g} {r['base']['path']} | weight {r['weight']['terms']}t res/eps={r['weight']['res']/r['eps']:.2g} {r['weight']['path']} moved/eps={r['values_moved']/r['eps']:.2g}"
          f" | resolve {r['resolve']['terms']}t {r['resolve']['path']} | miss: missed={r['missed']} {r['miss']['terms']}t")
print('\nALL FITS: change of terms vs baseline')
for rule in ['weight','resolve','miss']:
    c=collections.Counter()
    for r in rows:
        real = any(w>0.01 for w in r['neg_weights'])
        d=r[rule]['terms']-r['base']['terms']
        c[('root of the samples' if real else 'spurious only', 'same' if d==0 else f'+{d}')]+=1
    print(rule, dict(c))
print('\nspurious-only fits that gain terms')
for r in rows:
    if not any(w>0.01 for w in r['neg_weights']):
        for rule in ['weight','miss']:
            if r[rule]['terms']!=r['base']['terms']:
                print(' ',rule,r['test'][:60],r['scalar'],f"n={r['n']} eps={r['eps']:.0e} z={r['neg_roots']} w={r['neg_weights']} base {r['base']['terms']}t {r['base']['res']:.1e} -> {r[rule]['terms']}t {r[rule]['res']:.1e}")
print('\nweights solve path')
for rule in ['base','weight','resolve','miss']:
    c=collections.Counter()
    for r in rows:
        p=r[rule]['path']; c['dense' if p.startswith('dense') else ('cg0-1' if p in('cg0','cg1') else 'cg2+')]+=1
    print(rule,dict(c))
print('\nmax values_moved/eps and /res over spurious-only non-fixture fits with eps above rounding:',
  max((r['values_moved']/r['eps'] for r in rows if not any(w>0.01 for w in r['neg_weights']) and 'oracle' not in r['test'] and r['eps']>1e-16),default=0))
print('missed flagged:',sum(r['missed'] for r in rows),' taken:',sum(r['miss_takes_resolve'] for r in rows))
for r in rows:
    if r['missed'] and not any(w>0.01 for w in r['neg_weights']): print('  missed, spurious only:',r['test'][:70],r['scalar'],r['eps'],r['base']['res'],r['neg_weights'],'->',r['miss']['terms'],'terms vs',r['base']['terms'])
