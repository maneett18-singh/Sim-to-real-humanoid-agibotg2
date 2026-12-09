"""Prepare isolated 50/4 LeRobot-v2 datasets; link videos, recompute train-only stats."""
import json,os,shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
ROOT=Path(__file__).resolve().parent

def stats(v):
    return {k:f(v,axis=0).tolist() for k,f in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]}|{'q01':np.quantile(v,.01,axis=0).tolist(),'q99':np.quantile(v,.99,axis=0).tolist()}
def prepare():
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text());src=(ROOT/cfg['source']).resolve()
    manifest=json.loads((ROOT/cfg['act_manifest']).read_text());info=json.loads((src/'meta/info.json').read_text())
    for split,ids in [('train',manifest['train_episodes']),('validation',manifest['validation_episodes'])]:
        out=ROOT/cfg[split+'_data'];signature={'source':str(src),'source_episode_indices':ids}
        if (out/'prepared.json').exists():
            if json.loads((out/'prepared.json').read_text())!=signature:raise ValueError('Existing dataset split differs')
            continue
        if out.exists():raise FileExistsError(f'Incomplete output: {out}')
        (out/'meta').mkdir(parents=True);all_state=[];all_action=[];episodes=[];offset=0
        for new,old in enumerate(ids):
            old_path=src/info['data_path'].format(episode_chunk=old//info['chunks_size'],episode_index=old)
            table=pq.read_table(old_path);n=len(table)
            all_state.append(np.array(table['observation.state'].to_pylist()));all_action.append(np.array(table['action'].to_pylist()))
            for name,values in [('episode_index',np.full(n,new,dtype=np.int64)),('index',np.arange(offset,offset+n,dtype=np.int64))]:
                table=table.set_column(table.schema.get_field_index(name),name,pa.array(values))
            dest=out/info['data_path'].format(episode_chunk=new//info['chunks_size'],episode_index=new);dest.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,dest)
            for key,feature in info['features'].items():
                if feature['dtype']!='video':continue
                original=src/info['video_path'].format(episode_chunk=old//info['chunks_size'],episode_index=old,video_key=key)
                link=out/info['video_path'].format(episode_chunk=new//info['chunks_size'],episode_index=new,video_key=key)
                link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to(original)
            episodes.append({'episode_index':new,'tasks':['Lift the loaded bin vertically by 20 cm and hold it level.'],'length':n});offset+=n
        meta=dict(info);meta.update(total_episodes=len(ids),total_frames=offset,total_videos=len(ids)*3,total_chunks=1,splits={'train':f'0:{len(ids)}'})
        (out/'meta/info.json').write_text(json.dumps(meta,indent=2)+'\n')
        for f in ['modality.json','tasks.jsonl']:shutil.copy2(src/'meta'/f,out/'meta'/f)
        (out/'meta/episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in episodes))
        st={'observation.state':stats(np.concatenate(all_state)), 'action':stats(np.concatenate(all_action))}
        (out/'meta/stats.json').write_text(json.dumps(st,indent=2)+'\n')
        (out/'prepared.json').write_text(json.dumps(signature,indent=2)+'\n')
    print('Prepared: 50 training episodes; 4 held-out episodes; videos linked unchanged.')
if __name__=='__main__':prepare()
