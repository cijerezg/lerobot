"""Read-only configured data/cache gate; does not instantiate a model or train."""
import argparse,json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import torch,yaml
import pandas as pd
from lerobot.datasets.diverse_actor_selection import open_federated_corpus,select_actor_anchors,holdout_episode_ids
from lerobot.rl.data_sources.diverse_actor_buffer import DiverseSampleSpec
from lerobot.rl.data_sources.diverse_actor_cache import find_cache
from lerobot.rl.buffer import ReplayBuffer
p=argparse.ArgumentParser();p.add_argument('--config',default='config_rl_validate.yaml');args=p.parse_args()
cfg=yaml.safe_load(Path(args.config).read_text());root=Path(cfg['diverse']['root'])
policy_type=cfg['policy'].get('type')
if policy_type=='flux3_rl':
    sources=cfg['dataset']['sources']
    for s in sources:
        r=Path(s['root']);info=json.loads((r/'meta/info.json').read_text())
        if cfg.get('cache_policy')=='require' and cfg.get('buffer_cache_dir'):
            proxy=SimpleNamespace(root=r,meta=SimpleNamespace(total_frames=info['total_frames'],total_episodes=info['total_episodes']))
            keys=[k for k in info['features'] if k.startswith('observation.')]
            fp=ReplayBuffer._dataset_fingerprint(proxy,state_keys=keys,image_storage_dtype=cfg['policy'].get('image_storage_dtype','uint8'),image_storage_size=cfg['policy'].get('image_storage_size'),image_stride=cfg['policy'].get('image_stride',1))
            path=Path(cfg['buffer_cache_dir'])/fp/'metadata.json';assert path.is_file(),path
            metadata=json.loads(path.read_text());assert metadata['num_transitions']==info['total_frames']
    for k in ('video_vae_id','text_encoder_id'):
        v=cfg['policy'].get(k)
        if v and not ':' in str(v):
            assert Path(v).exists(),f'Missing {k}: {v}'
    val=Path(cfg['val_dataset_path']);vi=json.loads((val/'meta/info.json').read_text())
    print(f'PASS (flux3_rl): {len(sources)} ReBot sources, {vi["total_episodes"]} validation episode(s) ({vi["total_frames"]} frames); assets verified.')
    raise SystemExit(0)
# diverse.enabled: false (2026-11-15, tube-only run): the corpus is not read, so none of its checks apply.
diverse_on=bool(cfg['diverse'].get('enabled'));episodes=anchors=0;diverse_outside_pool=False;stats_root=None
stats=torch.load(cfg['policy']['embodiment_stats_path'],map_location='cpu',weights_only=False)
assert stats['chunk_size']==cfg['policy']['chunk_size']
assert stats['encoding']==cfg['policy']['action_encoding']
if cfg['policy'].get('hand_block'):
    assert stats.get('hand_block'), 'Configured hand block needs hand normalization statistics'
if diverse_on:
    selection=select_actor_anchors(open_federated_corpus(root));held=holdout_episode_ids(root)
    assert len(held)==18 and not set(selection.episode_ids)&held
    # select_actor_anchors verifies corrected corpora against their audited manifest.
    # Compare caches and statistics to that selection, rather than the old v3 totals.
    anchors,episodes=len(selection.rows),len(selection.episode_ids)
    # Older artifacts recorded the holdout explicitly; current ones use per-layout counts.
    if 'probe_holdout' in stats:
        assert set(stats['probe_holdout'])==held
    # The artifact records the diverse corpus it was built from. A re-keyed corpus (task renames,
    # excluded_episodes.json) is a different selection; as for ReBot roots below, that is listed, not
    # fatal: with a pretrained_path that carries processors the artifact is not read. The counts are
    # then checked against the recorded corpus, so the artifact is at least self-consistent.
    stats_diverse={r.split(':',1)[1] for rows in stats['roots'].values() for r in rows if r.startswith('diverse:')}
    assert len(stats_diverse)==1,stats_diverse
    stats_root=Path(next(iter(stats_diverse)));diverse_outside_pool=stats_root.resolve()!=root.resolve()
    stats_selection=select_actor_anchors(open_federated_corpus(stats_root)) if diverse_outside_pool else selection
    for i,count in Counter(int(row['action_layout_id']) for row in stats_selection.rows).items():
        assert tuple(stats['counts'][i].tolist())==(count,count),(i,stats['counts'][i],count)
    cache=find_cache(root,cfg['diverse']['cache_dir'],DiverseSampleSpec(),anchors=anchors,episodes=episodes)
    assert cache is not None,'Configured diverse cache is missing'
    meta=json.loads((cache/'metadata.json').read_text());assert meta['built_rows']==anchors and not meta['partial']
sources=cfg['dataset']['sources']
# The ReBot stats pool is matched by data (frame + episode counts), not by path: a re-keyed
# root (hardlink twin under a new name) is the same data. Sources the pool never saw are
# listed, not fatal: with a pretrained_path that carries processors, normalization comes
# from the checkpoint and the stats file is not read (MolmoAct2Trainer, "stats source").
# The 2026-10-04 mix keeps the 09-21 stats (user, 2026-10-04): pool roots that are gone are skipped.
def _counts(r):
    info=json.loads((Path(r)/'meta/info.json').read_text());return (info['total_frames'],info['total_episodes'])
pooled={_counts(r) for r in stats['roots']['rebot_b601_joint7_commanded'] if (Path(r)/'meta/info.json').is_file()}
outside_pool=[s['root'] for s in sources if _counts(s['root']) not in pooled]
for s in sources:
    r=Path(s['root']);info=json.loads((r/'meta/info.json').read_text())
    proxy=SimpleNamespace(root=r,meta=SimpleNamespace(total_frames=info['total_frames'],total_episodes=info['total_episodes']))
    keys=[k for k in info['features'] if k.startswith('observation.')]
    fp=ReplayBuffer._dataset_fingerprint(proxy,state_keys=keys,image_storage_dtype=cfg['policy'].get('image_storage_dtype','uint8'),image_storage_size=cfg['policy'].get('image_storage_size'),image_stride=cfg['policy'].get('image_stride',3))
    path=Path(cfg['buffer_cache_dir'])/fp/'metadata.json';assert path.is_file(),path
    metadata=json.loads(path.read_text());assert metadata['num_transitions']==info['total_frames']
val=Path(cfg['val_dataset_path']);vi=json.loads((val/'meta/info.json').read_text())
parameters=cfg['probe_parameters']
if parameters.get('enable_subtask_sweep'):
    labels=set(pd.read_parquet(val/'meta/subtasks.parquet').index.astype(str))
    missing=set(parameters.get('subtask_sweep_labels') or [])-labels
    assert not missing, f'Subtask sweep labels absent from {val}: {sorted(missing)}'
if parameters.get('enable_subtask_scene_sweep'):
    frames=json.loads(Path(parameters['subtask_scene_sweep_frames']).read_text())
    episode_table=pd.concat(pd.read_parquet(p) for p in (val/'meta/episodes').rglob('*.parquet'))
    starts=dict(zip(episode_table.episode_index,episode_table.dataset_from_index))
    ends=dict(zip(episode_table.episode_index,episode_table.dataset_to_index))
    windows=json.loads((val/'meta/subtask_windows.json').read_text())['episodes']
    assert frames, 'Scene sweep has no reviewed frames'
    for frame in frames:
        ep,index=frame['episode_idx'],frame['global_idx']
        assert ep in starts and starts[ep]+frame['frame_idx']==index and starts[ep]<=index<ends[ep], frame
        labels=[w['subtask'] for w in windows[str(ep)] if w['from_index']<=index<w['to_index']]
        assert labels==[frame['gt_subtask']], (frame,labels)
        assert frame['gt_subtask'] in ['grasp '+name for name in frame['present']]+['return to home'],frame

print(f'PASS: {len(sources)} ReBot sources ({len(outside_pool)} outside the stats pool: {outside_pool}), diverse {"off" if not diverse_on else "root outside the stats pool: "+str(stats_root) if diverse_outside_pool else "root in the stats pool"}, {vi["total_episodes"]} validation episodes; {episodes} diverse training episodes / {anchors} anchors; configured stats and caches agree.')
