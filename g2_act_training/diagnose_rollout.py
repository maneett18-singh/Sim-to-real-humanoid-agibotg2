"""Read-only comparisons of recorded expert observations and a failed ACT rollout."""
import json
from pathlib import Path
import av
import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor.factory import load_pretrained_policy_processors
from common import ROOT, CAMERAS, load_config, project_path, save_json
from image_utils import resize_with_padding


def main():
    torch.set_num_threads(4)
    rollout = ROOT/"outputs/rollouts/act_best_episode4_run02"
    provenance = json.loads((rollout/"evaluation.json").read_text())
    source = Path(provenance["source"])
    cfg = load_config()
    checkpoint = Path(provenance["checkpoint"])
    model_cfg = ACTConfig.from_pretrained(checkpoint)
    model = ACTPolicy.from_pretrained(checkpoint, config=model_cfg).eval()
    pre, post = load_pretrained_policy_processors(str(checkpoint))
    dataset = LeRobotDataset(cfg["data"]["repo_id"], root=project_path(cfg["data"]["output"]),
                            episodes=[provenance["episode"]], video_backend="pyav")

    def predict(observation):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            actions = post(model.predict_action_chunk(pre(observation)).float()).cpu().numpy()[0]
        return actions

    with h5py.File(source/"motion.hdf5") as h:
        phase = h["phase"].asstr()[:]
        commanded = h["action/gripper_velocity"][:]
        names = h["joint_names"].asstr()[:].tolist()
        arms = h["arm_joint_names"].asstr()[:].tolist()
        expert_q = h["state/joint/position"][:][:, [names.index(n) for n in arms]]
    chosen = [0]
    for name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase==name)
        chosen.extend([int(indices[0]), int(indices[len(indices)//2]), int(indices[-1])])
    report = {"checkpoint": str(checkpoint), "recorded_observations": []}
    initial_teacher = None
    for index in sorted(set(chosen)):
        sample = dataset[index]
        obs = {k: v for k,v in sample.items() if k.startswith("observation.")}
        actions = predict(obs)
        if index == 0:
            initial_teacher = actions
        target_index = min(index+1,len(phase)-1)
        report["recorded_observations"].append({"frame": index,"phase": phase[index],
            "true_gripper_open": (commanded[target_index]>0).astype(float).tolist(),
            "predicted_gripper_open": actions[0,14:].tolist(),
            "first_10_predicted_gripper_mean": actions[:10,14:].mean(0).tolist()})
    live = np.load(rollout/"rollout.npz")
    obs = {"observation.state": torch.from_numpy(live["state"][0].copy())}
    canvas = Image.new("RGB", (640, 350*3), (20,20,20))
    draw = ImageDraw.Draw(canvas)
    photometry = {}
    first_sample = dataset[0]
    for i,camera in enumerate(CAMERAS):
        with av.open(str(rollout/f"{camera}.mp4")) as video:
            image = next(video.decode(video=0)).to_ndarray(format="rgb24")
        image = resize_with_padding(image,(320,320))
        recorded = (first_sample[f"observation.images.{camera}"].numpy().transpose(1,2,0)*255).clip(0,255).astype("uint8")
        obs[f"observation.images.{camera}"] = torch.from_numpy(image.copy()).permute(2,0,1).float()/255
        photometry[camera] = {"recorded_mean_rgb": float(recorded.mean()),"rollout_mean_rgb": float(image.mean()),
                             "pixel_mae": float(np.abs(recorded.astype(float)-image).mean())}
        canvas.paste(Image.fromarray(recorded),(0,i*350+30))
        canvas.paste(Image.fromarray(image),(320,i*350+30))
        draw.text((5,i*350+8),camera+" recorded training renderer",fill="white")
        draw.text((325,i*350+8),"rollout interactive renderer",fill="white")
    canvas.save(rollout/"renderer_comparison.jpg")
    live_initial = predict(obs)
    report["initial_images_comparison"] = photometry
    report["initial_prediction_difference_arm_rmse_rad"] = float(np.sqrt(np.mean((initial_teacher[:10,:14]-live_initial[:10,:14])**2)))
    rows=[]
    for index in [0,90,150,300,600,899]:
        distances = np.sqrt(np.mean((expert_q-live["state"][index,:14])**2,axis=1))
        nearest=int(distances.argmin())
        rows.append({"rollout_frame":index,"nearest_expert_frame":nearest,"nearest_phase":phase[nearest],
                     "joint_rmse_rad":float(distances[nearest])})
    report["nearest_expert_states"] = rows
    report["final_tracking_rmse_rad"] = float(np.sqrt(np.mean((live["state"][-300:,:14]-live["action"][-300:,:14])**2)))
    report["live_gripper_prediction_min"] = live["raw_action"][:,14:].min(0).tolist()
    report["live_gripper_prediction_max"] = live["raw_action"][:,14:].max(0).tolist()
    save_json(rollout/"diagnosis.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
