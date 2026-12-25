import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1])]
print(len(rows),"fits; negative roots:",sum(len(r['neg_roots']) for r in rows))
g=collections.defaultdict(list)
for r in rows: g[r['test']].append(r)
for t,rs in sorted(g.items()):
    print(f"\n{t}  ({len(rs)} fits)")
    for r in rs[:int(sys.argv[2]) if len(sys.argv)>2 else 6]:
        sc=r['scalar']
        print(f"  {sc} n={r['n']} M={r['max_terms']} eps={r['eps']:.0e} rank={r['rank']} z={['%.3g'%z for z in r['neg_roots']]} |w|={['%.1e'%w for w in r['neg_weights']]} kept={r['neg_kept']}"
              f" | base t={r['base']['terms']} res={r['base']['res']:.1e} {r['base']['path']}"
              f" | wt t={r['weight']['terms']} res={r['weight']['res']:.1e} {r['weight']['path']}"
              f" | rs res={r['resolve']['res']:.1e} {r['resolve']['path']}"
              f" | missed={r['missed']} take={r['miss_takes_resolve']} moved={r['values_moved']:.1e}")
