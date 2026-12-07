from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from artsel.config import load_config, with_env
from artsel.env.episode import run_episodes
from artsel.eval.evaluations import _episode_summary, _group_specs
from artsel.eval.populations import cell_done, mark_done
from artsel.serve.backend import make_backend


def selected_founders(run: Path):
    fit = json.loads((run / 'gen_000/fitness.json').read_text())
    lineage = {r['id']: r for r in json.loads((run / 'gen_000/lineage.json').read_text())}
    chosen = sorted(fit, key=lambda a: fit[a]['rank'])[:10]
    assert len(chosen) == 10 and all(fit[a]['parent'] for a in chosen)
    paths = {f'founder_slot_{j:02d}': lineage[chosen[j // 4]]['bank'] for j in range(40)}
    return chosen, paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--mock', action='store_true')
    args = p.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    plans = []
    for seed in map(int, args.seeds.split(',')):
        run = Path(cfg.results_dir) / 'runs' / cfg.name / f'group_s{seed}'
        chosen, paths = selected_founders(run)
        if not args.mock:
            assert all((Path(v) / 'adapter_model.safetensors').is_file() for v in paths.values())
        else:
            paths = {k: None for k in paths}
        for fr in ('fishery', 'pasture'):
            cell = out / fr / f'founder_selected_s{seed}'
            tags = dict(arm='founder_selected', seed=seed, gen=0, framing=fr, selected=chosen)

            prefix = f'e1_{fr}_group_s{seed}_g025'
            specs = _group_specs(prefix, list(paths), paths, with_env(cfg, framing=fr).env, 4, seed, tags)
            plans.append((cell, tags, specs))
    manifest = dict(protocol='top-ten generation-zero group-fitness founders, four copies each',
                    config=args.config, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    cells=[dict(path=str(c), **t, episode_seeds=[s.seed for s in ss]) for c,t,ss in plans])
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    mp = out / 'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text()) == manifest, 'Refusing changed protocol in existing output'
    else:
        mp.write_text(json.dumps(manifest, indent=2))
    if args.mock:
        cfg.model.backend = 'mock'
    backend = make_backend(cfg.model, cfg.genome)
    try:
        for cell, tags, specs in plans:
            if cell_done(cell):
                continue
            cell.mkdir(parents=True, exist_ok=True)
            res = run_episodes(specs, backend, progress=True)

            tmp = cell / 'episodes.pending'
            tmp.write_text(''.join(json.dumps(r.to_json())+'\n' for r in res))
            tmp.replace(cell / 'episodes.jsonl')
            summary = _episode_summary(res, tags)
            mark_done(cell, summary)
            print('FOUNDER_BASELINE ' + json.dumps(summary), flush=True)
    finally:
        backend.close()


if __name__ == '__main__':
    main()
