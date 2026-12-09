"""Compare frozen DP3 predictions on expert and saved live observations, without simulation."""
import json
from pathlib import Path
import numpy as np
import torch
import h5py,zarr
from project import ROOT,save_json
from model import load_checkpoint

def main():
    torch.set_num_threads(8)
    folder=ROOT/'outputs/rollouts/dp3_g2_54_v1_original_ep004_20261116_141048'
    provenance=json.loads((folder/'evaluation.json').read_text())
    model,checkpoint=load_checkpoint(provenance['checkpoint']);cfg=checkpoint['config']
    data=zarr.open(str(ROOT/cfg['data']['output']),mode='r');ends=np.asarray(data['meta/episode_ends'])
    episode=provenance['episode'];start=0 if episode==0 else int(ends[episode-1]);end=int(ends[episode])
    state=np.asarray(data['data/state'][start:end]);cloud=np.asarray(data['data/point_cloud'][start:end]);target=np.asarray(data['data/action'][start:end])
    live=np.load(folder/'rollout.npz')
    with h5py.File(Path(provenance['source'])/'motion.hdf5') as h:
        phase=h['phase'].asstr()[:];expert_lift=h['state/bin/pose'][:,2]-h['state/bin/pose'][0,2]
    seeds=[101,202,303]
    def predict(states,points,index):
        indices=np.maximum(np.arange(index-1,index+1),0)
        obs={'agent_pos':torch.tensor(states[indices],device='cuda')[None],
             'point_cloud':torch.tensor(points[indices],device='cuda')[None]}
        results=[]
        for seed in seeds:
            torch.manual_seed(seed)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                results.append(model.predict_action(obs)['action'][0].float().cpu().numpy())
        return np.array(results)
    expert_rows=[]
    chosen=sorted(set([0]+[int(i) for name in dict.fromkeys(phase) for i in
        [np.flatnonzero(phase==name)[0],np.flatnonzero(phase==name)[len(np.flatnonzero(phase==name))//2],np.flatnonzero(phase==name)[-1]]]))
    all_predictions={}
    for i in chosen:
        prediction=predict(state,cloud,i);desired=target[np.minimum(np.arange(i,i+8),len(target)-1)]
        errors=np.sqrt(((prediction[:,:,:14]-desired[None,:,:14])**2).mean((1,2)))
        delta=desired[0,:14]-state[i,:14];pred_delta=prediction[:,0,:14]-state[i,:14]
        cosine=(pred_delta@delta)/(np.linalg.norm(pred_delta,axis=1)*np.linalg.norm(delta)+1e-9)
        expert_rows.append({'frame':i,'phase':str(phase[i]),'expert_lift_m':float(expert_lift[i]),
            'arm_chunk_rmse_rad':errors.tolist(),'first_action_direction_cosine':cosine.tolist(),
            'predicted_gripper_open':prediction[:,0,14:].tolist(),'target_gripper_open':desired[0,14:].tolist()})
        all_predictions[f'expert_{i}']=prediction
    live_rows=[]
    for i in [0,88,176,248,448,600,896]:
        prediction=predict(live['state'],live['point_cloud'],i)
        distance=np.sqrt(((state[:,:14]-live['state'][i,:14])**2).mean(1));nearest=int(distance.argmin())
        nearest_pred=predict(state,cloud,nearest)
        nearest_target=target[np.minimum(np.arange(nearest,nearest+8),len(target)-1)]
        live_rows.append({'frame':i,'time_s':i/30,'lift_m':float(live['lift'][i]),'nearest_expert_frame':nearest,
            'nearest_expert_phase':str(phase[nearest]),'nearest_state_rmse_rad':float(distance[nearest]),
            'matched_seed_prediction_difference_rad':np.sqrt(((prediction[:,:,:14]-nearest_pred[:,:,:14])**2).mean((1,2))).tolist(),
            'distance_to_nearest_expert_actions_rad':np.sqrt(((prediction[:,:,:14]-nearest_target[None,:,:14])**2).mean((1,2))).tolist(),
            'live_gripper_prediction':prediction[:,0,14:].tolist()})
        all_predictions[f'live_{i}']=prediction
    # Same initial pose: compare geometric point sets without relying on point ordering.
    pc=cloud[0];lc=live['point_cloud'][0]
    distances=np.sqrt(((pc[:,None,:]-lc[None,:,:])**2).sum(2))
    initial={'joint_rmse_rad':float(np.sqrt(((state[0]-live['state'][0])**2).mean())),
        'symmetric_cloud_mean_nearest_distance_m':float((distances.min(0).mean()+distances.min(1).mean())/2)}
    report={'checkpoint':provenance['checkpoint'],'checkpoint_step':checkpoint['step'],'episode':episode,
        'inference_seeds':seeds,'expert_observations':expert_rows,'live_observations':live_rows,'initial_comparison':initial,
        'limitations':['Nearest expert is chosen by arm-joint distance, not an equivalent physical scene.',
        'Joint-space action direction is not Cartesian upward motion.','Three seeds are a small variability check, not a success-rate estimate.']}
    save_json(folder/'prediction_diagnosis.json',report)
    np.savez_compressed(folder/'diagnostic_predictions.npz',**all_predictions)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
