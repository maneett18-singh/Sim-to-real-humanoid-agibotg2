"""Small CPU checks for coordinate frames, deterministic scenes and sensor noise."""
import json
import numpy as np
import yaml
import tempfile
from pathlib import Path
from configuration import ROOT,REPO,load_config,sample_episode,heldout_scenarios,save_json
from geometry import asset_profile,grasp_transforms,transform
from capture import corrupt_depth_points


def main():
    cfg=load_config()
    profiles={family:asset_profile(asset,family) for family,asset in [
        ('original',REPO/cfg['task']['runtime']/'assets/bin.usdc'),('nvidia',(ROOT/cfg['paths']['nvidia']).resolve())]}
    for family in profiles:
        a=sample_episode(cfg,42,family,profiles[family]);b=sample_episode(cfg,42,family,profiles[family])
        assert json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)
        assert '!!python' not in yaml.dump(a['initial_joints'])
        assert .85<=a['span_scale']<=1.15 and .85<=a['height_scale']<=1.15
        g=a['geometry'];dims=np.array(g['dimensions'])
        expected=[.594*a['span_scale'],.396,.22*a['height_scale']]
        if family=='nvidia':expected=[expected[1],expected[0],expected[2]]
        np.testing.assert_allclose(np.array(g['visual_dimensions_m'])*g['scale'],expected,atol=1e-7)
        assert .5<=a['bin_mass_kg']<=2 and 1<=len(a['parts'])<=8
        assert all(type(value) is float for value in a['initial_joints'].values())
        from scene import build_scene
        from pxr import Usd,UsdGeom
        with tempfile.TemporaryDirectory() as directory:
            build_scene(directory,cfg,a,REPO/cfg['task']['runtime'],{})
            stage=Usd.Stage.Open(str(Path(directory)/'scene.usda'))
            matrix=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/LoadedBin')))
            np.testing.assert_allclose(np.linalg.norm(matrix[:3,:3],axis=1),a['geometry']['scale'],rtol=1e-5)
    for s in heldout_scenarios(42):assert not .85<=s['span_scale']<=1.15
    cfg['bin']['span_scale_range']=[1.,1.];cfg['bin']['height_scale_range']=[1.,1.]
    sample=sample_episode(cfg,42,'original',profiles['original'])
    pose=transform([0,0,0],[np.sqrt(.5),0,0,np.sqrt(.5)])
    np.testing.assert_allclose(grasp_transforms(pose,cfg['task']),grasp_transforms(pose,cfg['task'],sample['geometry']),atol=1e-7)
    points=np.array([[.1,.2,.5],[.2,-.1,.6]],dtype=np.float32);before=points.copy()
    noisy=corrupt_depth_points(points,{'std_m':.001,'quantization_m':.001,'dropout_fraction':0.},np.random.RandomState(42))
    np.testing.assert_array_equal(points,before)
    np.testing.assert_allclose(noisy[:,:2]/noisy[:,2,None],points[:,:2]/points[:,2,None],atol=1e-6)
    report={'success':True,'checks':['seeded sampling','plain-float legacy YAML','range separation','original baseline grasp recovery','depth ray preservation','clean points unchanged']}
    save_json(ROOT/'setup_checks.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
