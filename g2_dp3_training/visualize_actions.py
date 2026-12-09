"""Show saved eight-action chunks as Cartesian TCP paths over measured head points.
No new inference: raw_action rows are the exact eight predictions consumed per query.
"""
import argparse,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import h5py
import plotly.graph_objects as go
from project import ROOT,save_json
from point_cloud import pose_matrix

class Kinematics:
    def __init__(self,urdf):
        root=ET.parse(urdf).getroot();self.joints={}
        for joint in root.findall('joint'):
            origin=joint.find('origin');axis=joint.find('axis')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            T=np.eye(4);T[:3,3]=xyz
            for a,angle in zip([np.array([0,0,1]),np.array([0,1,0]),np.array([1,0,0])],rpy[::-1]):T[:3,:3]=T[:3,:3]@self.rotation(a,angle)
            self.joints[joint.find('child').get('link')]=(joint.find('parent').get('link'),joint.get('name'),joint.get('type'),T,
                np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.array([1.,0,0]))
    @classmethod
    def from_usd(cls,filename):
        from pxr import Usd,UsdPhysics
        obj=cls.__new__(cls);obj.joints={}
        stage=Usd.Stage.Open(str(filename))
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):continue
            joint=UsdPhysics.Joint(prim);parents=joint.GetBody0Rel().GetTargets();children=joint.GetBody1Rel().GetTargets()
            if not parents or not children:continue
            def local(position,rotation):
                q=rotation.Get();return pose_matrix([*position.Get(),q.GetReal(),*q.GetImaginary()])
            a=local(joint.GetLocalPos0Attr(),joint.GetLocalRot0Attr())
            b=local(joint.GetLocalPos1Attr(),joint.GetLocalRot1Attr())
            kind='revolute' if prim.IsA(UsdPhysics.RevoluteJoint) else 'fixed'
            axis=np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())] if kind=='revolute' else np.array([1.,0,0])
            child=str(children[0]).rsplit('/',1)[-1];parent=str(parents[0]).rsplit('/',1)[-1]
            obj.joints[child]=(parent,prim.GetName(),kind,a,axis,np.linalg.inv(b))
        return obj

    @staticmethod
    def rotation(axis,angle):
        axis=axis/np.linalg.norm(axis);x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
    def link(self,name,q):
        if name not in self.joints:return np.eye(4)
        entry=self.joints[name];parent,joint,kind,T,axis=entry[:5];tail=entry[5] if len(entry)>5 else np.eye(4);motion=np.eye(4)
        if kind in ['continuous','revolute']:motion[:3,:3]=self.rotation(axis,q.get(joint,0.))
        elif kind=='prismatic':motion[:3,3]=axis*q.get(joint,0.)
        return self.link(parent,q)@T@motion@tail
    def tcp(self,q):return np.array([self.link('gripper_'+s+'_center_link',q)[:3,3] for s in ['l','r']])

def main(args):
    folder=Path(args.rollout).resolve();out=folder/'trajectory_view';out.mkdir(exist_ok=True)
    a=np.load(folder/'rollout.npz');meta=json.loads((folder/'evaluation.json').read_text());source=Path(meta['source'])
    fk=Kinematics.from_usd(ROOT.parent/'GenieSimAssets/robot/G2_omnipicker/robot_fix.usda')
    initial=json.loads((folder/'initial_state.json').read_text())
    calibration=json.loads((folder/'point_cloud_calibration.json').read_text());base=np.array(calibration['world_from_base'])
    with h5py.File(source/'motion.hdf5') as h:
        names=h['joint_names'].asstr()[:].tolist();arm=h['arm_joint_names'].asstr()[:].tolist();q0=dict(zip(names,initial['joints']))
        errors=[]
        for i in [0,len(h['timestamp'])//2,len(h['timestamp'])-1]:
            q=dict(zip(names,h['state/joint/position'][i]));points=fk.tcp(q)
            world=points@base[:3,:3].T+base[:3,3]
            errors.append(float(np.max(np.linalg.norm(world-h['state/tcp_pose'][i,:,:3],axis=1))))
    save_json(out/'geometry_checks.json',{'maximum_tcp_position_error_m':max(errors),'samples':3})
    if max(errors)>.002:raise ValueError(f'FK does not match recorded TCP: {errors}')
    samples=[]
    for i in range(0,len(a['state'])-7,8):
        q=q0.copy();q.update(zip(arm,a['state'][i,:14]));start=fk.tcp(q);paths=[start]
        for command in a['raw_action'][i:i+8]:
            q.update(zip(arm,command[:14]));paths.append(fk.tcp(q))
        camera_world=pose_matrix(a['camera_pose'][i])[:3,3]
        camera=(np.linalg.inv(base)@np.r_[camera_world,1])[:3]
        pc=a['point_cloud'][i];distance=np.linalg.norm(pc-camera,axis=1)
        samples.append((i,pc,distance,np.array(paths)))
    low=min(float(s[2].min()) for s in samples);high=max(float(s[2].max()) for s in samples)
    def traces(sample):
        i,pc,d,path=sample
        result=[go.Scatter3d(x=pc[:,0],y=pc[:,1],z=pc[:,2],mode='markers',name='Head depth',
          marker={'size':2,'color':d,'colorscale':'Turbo','cmin':low,'cmax':high,'opacity':.7,'colorbar':{'title':'Head distance (m)'}})]
        for side,name in enumerate(['Left hand','Right hand']):
            p=path[:,side];result.append(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines+markers',name=name,
                line={'color':'#00ee50','width':8,'dash':'solid' if side==0 else 'dash'},marker={'size':5,'color':'#00ee50'},
                text=['Measured TCP']+[f'Predicted action {j}' for j in range(1,9)],hovertemplate='%{text}<br>x=%{x:.3f} y=%{y:.3f} z=%{z:.3f}<extra>'+name+'</extra>'))
        return result
    frames=[go.Frame(name=str(s[0]),data=traces(s),layout={'title':f'8 predicted actions at t={s[0]/30:.2f}s — green TCP paths'}) for s in samples]
    fig=go.Figure(data=traces(samples[0]),frames=frames)
    fig.update_layout(template='plotly_dark',title='8 predicted actions — green TCP paths',height=780,
        scene={'xaxis':{'title':'Base X (m)','range':[.25,1.35]},'yaxis':{'title':'Base Y (m)','range':[-.6,.6]},'zaxis':{'title':'Base Z (m)','range':[.7,1.5]},'aspectmode':'data','uirevision':'camera'},
        uirevision='keep-view',margin={'l':0,'r':0,'t':70,'b':80},
        updatemenus=[{'type':'buttons','buttons':[{'label':'Play','method':'animate','args':[None,{'frame':{'duration':267,'redraw':True},'transition':{'duration':0},'fromcurrent':True}]},
            {'label':'Pause','method':'animate','args':[[None],{'mode':'immediate','frame':{'duration':0,'redraw':False}}]}]}],
        sliders=[{'steps':[{'label':f'{s[0]/30:.1f}s','method':'animate','args':[[str(s[0])],{'mode':'immediate','frame':{'duration':0,'redraw':True},'transition':{'duration':0}}]} for s in samples]}])
    fig.write_html(str(out/'predicted_8_actions.html'),include_plotlyjs=True)
    np.savez_compressed(out/'trajectories.npz',frame=np.array([s[0] for s in samples]),tcp_paths=np.array([s[3] for s in samples]),distance_range=[low,high])
    save_json(out/'description.json',{'source':'Exact saved raw predictions, before slew/joint limits','points':'Measured head pointcloud in robot-base metres',
        'distance':'Euclidean distance from the measured head camera centre; fixed colour scale across time','prediction_horizon_s':8/30,
        'green_paths':'Measured TCP followed by eight FK-predicted TCP positions for each hand. Joint targets do not predict contact dynamics.',
        'complete_chunks':len(samples),'fk_validation_max_error_m':max(errors)})
    print(out/'predicted_8_actions.html')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rollout',default=ROOT/'outputs/rollouts/dp3_g2_54_v1_original_ep004_20261116_141048');main(p.parse_args())
