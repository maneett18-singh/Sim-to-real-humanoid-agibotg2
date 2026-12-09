"""Execute one real contact-based lift; numeric recording is separate from rendering."""
import json
import random
import time
from pathlib import Path
import h5py
import numpy as np
import omni.physx
from scipy.spatial.transform import Rotation
from pxr import UsdGeom
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from omni.kit.viewport.utility import get_active_viewport
from server.command_controller import CommandController
from server.ui_builder import UIBuilder
from configuration import ARM_NAMES,HEAD_NAMES,save_json
from geometry import transform,pose_array,grasp_transforms,mesh_boundary,parts_inside


class Collector:
    def __init__(self,folder,cfg,sample,runtime,for_render=False):
        self.folder=Path(folder);self.cfg=cfg;self.sample=sample;self.runtime=Path(runtime)
        self.world=World(stage_units_in_meters=1.,physics_dt=1/60,rendering_dt=1/30,device='cpu')
        self.ui=UIBuilder(world=self.world,debug=False)
        self.ctrl=CommandController(ui_builder=self.ui,enable_physics=True,enable_curobo=False,publish_ros=False,rendering_step=30,debug=False)
        self.ctrl._get_observation=lambda:None
        initial=sample['initial_joints']
        self.ctrl._init_robot_cfg('G2_omnipicker_fixed_dual.json',str(self.folder/'scene.usda'),init_position=[-.71,0,0],init_rotation=[1,0,0,0],init_joint_position=list(initial.values()),init_joint_names=list(initial))
        self.robot=self.ui.articulation;self.names=list(self.robot.dof_names)
        q=np.asarray(self.robot.get_joint_positions()).copy()
        for name,value in initial.items():q[self.names.index(name)]=value
        properties=self.robot.dof_properties
        invalid=[{'joint':n,'position':float(q[i]),'lower':float(properties['lower'][i]),'upper':float(properties['upper'][i])}
                 for i,n in enumerate(self.names) if q[i]<properties['lower'][i]-1e-5 or q[i]>properties['upper'][i]+1e-5]
        save_json(self.folder/('render_initial_joint_limits.json' if for_render else 'initial_joint_limit_diagnostics.json'),invalid)
        self.initial_arm_limit_invalid=any(item['joint'] in ARM_NAMES for item in invalid)
        sampled_invalid=[item for item in invalid if item['joint'] in HEAD_NAMES]
        if sampled_invalid:raise RuntimeError('Sampled starting joints exceed limits: '+str(sampled_invalid))
        # The legacy gripper target is 0.85 rad, above the USD limit of pi/4.
        # Initialize non-randomized joints within their actual limits before opening.
        q=np.clip(q,properties['lower'],properties['upper'])
        self.robot.set_joint_positions(q);self.robot.set_joint_velocities(np.zeros(len(q)))
        indices=np.array([self.names.index(n) for n in initial])
        self.robot.apply_action(ArticulationAction(joint_positions=q[indices],joint_indices=indices))
        self.ctrl._init_grippers();self.ctrl.gripper_L.reset_stiffness();self.ctrl.gripper_R.reset_stiffness()
        self.arm_names=ARM_NAMES;self.arm_idx=np.array([self.names.index(n) for n in ARM_NAMES])
        self.bin=RigidPrim('/World/LoadedBin',name='loaded_bin',reset_xform_properties=False,contact_filter_prim_paths_expr=['/G2/gripper_l_inner_link4','/G2/gripper_l_outer_link4','/G2/gripper_r_inner_link4','/G2/gripper_r_outer_link4'],max_contact_count=4096)
        self.bin.initialize()
        self.parts=RigidPrim('/World/Parts/Part_.*',name='parts',reset_xform_properties=False);self.parts.initialize()
        self.part_names=[str(p).rsplit('/',1)[-1] for p in self.parts.prim_paths]
        self.cameras={}
        for name,(path,width,height) in cfg['rendering']['cameras'].items():
            camera=Camera(prim_path=path,name='record_'+name,resolution=(width,height),frequency=30)
            camera.initialize();self.cameras[name]=camera
            if not for_render:camera._render_product.hydra_texture.set_updates_enabled(False)
        # No GUI viewport is needed in either headless stage. The rendering
        # stage keeps its three camera products enabled; physics needs none.
        viewport=get_active_viewport()
        if viewport is not None:viewport.updates_enabled=False
        self.part_boundary=mesh_boundary(np.load(self.runtime/'assets/part_sim_m.npz')['vertices'])
        self.tick=0;self.recording=False;self.file=None;self.frames=0;self.phase='setup'
        self.gripper_command=np.zeros(2);self.commanded_arm=q[self.arm_idx].copy();self.commanded_arm_velocity=np.zeros(14)
        self.max_tracking_error=0.
        self.pending_unintended_force=0.
        self.timings={'planning_seconds':0.,'physics_seconds':0.}
        if for_render:return
        # Fingers are deliberately excluded: their rim contact is required.
        # Arm links and gripper bases must not push the bin or environment.
        obstacle_paths=['/World/'+o['name'] for o in json.loads((self.folder/'obstacles.json').read_text())]
        arm_paths=[f'/G2/arm_{side}_link{i}' for side in ['l','r'] for i in range(1,8)]
        arm_paths+=['/G2/gripper_l_base_link','/G2/gripper_r_base_link']
        self.arm_contacts=RigidPrim(arm_paths,
            name='unintended_arm_contacts',reset_xform_properties=False,
            contact_filter_prim_paths_expr=[obstacle_paths+['/World/LoadedBin'] for _ in arm_paths],max_contact_count=16384)
        self.arm_contacts.initialize()
        # Initial state assignment is allowed here, before recording starts.
        # Screen the arms BEFORE they can push a randomly positioned bin.
        # Let the coupled gripper joints reach a physically consistent open
        # state away from the load. cuRobo must lock their settled values,
        # not the inconsistent zero-valued mimic joints at USD startup.
        self.reset_load(offset_m=[3,0,0])
        self.open_close('open',.8)
        q=np.asarray(self.robot.get_joint_positions()).copy()
        for name in ARM_NAMES:q[self.names.index(name)]=self.sample['initial_joints'][name]
        self.reset_load()
        self.initial_bin_pose=self.bin_pose()
        from motion import MotionPlanner
        obstacles=json.loads((self.folder/'obstacles.json').read_text())
        started=time.monotonic();self.planner=MotionPlanner(self,obstacles)
        self.timings['planning_seconds']+=time.monotonic()-started
        self.choose_safe_start(q,properties)
        self.hold(cfg['task']['settle_duration_s'])
        self.initial_bin_pose=self.bin_pose()
        save_json(self.folder/'initial_state.json',{'bin_pose':self.initial_bin_pose.tolist(),'part_poses':self.part_poses().tolist(),
            'head_camera_pose':self.camera_pose('head').tolist(),'joints':np.asarray(self.robot.get_joint_positions()).tolist()})
        if not parts_inside(self.initial_bin_pose,self.part_poses(),self.part_boundary,cfg['validation']['part_containment_tolerance_m'],self.sample['geometry']):raise RuntimeError('Parts did not settle inside the bin')
        velocity=np.asarray(self.bin.get_velocities())
        if np.max(np.abs(velocity))>cfg['validation']['max_start_velocity']:raise RuntimeError('Bin has not settled')
        self.check_head_view()
        self.planner.update_bin_pose(self.initial_bin_pose)
        valid,status=self.planner.valid_start(self.current_arm())
        if not valid:raise RuntimeError('Settled arm start is not collision-free: '+status)

    def reset_load(self,offset_m=(0,0,0)):
        position=np.asarray(self.sample['bin_position_m'])+offset_m
        yaw=Rotation.from_euler('z',self.sample['bin_yaw_deg'],degrees=True)
        quat=np.roll(yaw.as_quat(),1)
        self.bin.set_world_poses(positions=position[None,:],orientations=quat[None,:])
        self.bin.set_velocities(np.zeros((1,6)))
        positions=[];orientations=[]
        for part in self.sample['parts']:
            positions.append(position+yaw.apply([*part['xy_m'],part['z_m']]))
            orientations.append(np.roll(Rotation.from_euler('z',self.sample['bin_yaw_deg']+part['yaw_deg'],degrees=True).as_quat(),1))
        self.parts.set_world_poses(positions=np.array(positions),orientations=np.array(orientations))
        self.parts.set_velocities(np.zeros((len(positions),6)))

    def choose_safe_start(self,q,properties):
        original=dict(self.sample['initial_joints'])
        nominal=json.loads((self.runtime/'tasks/local/g2_cube_into_bin_smooth_20261107.json').read_text())['robot']['init_arm_pose']
        rng=random.Random(self.sample['seed']+1000000)
        trials=1 if self.sample['baseline'] else self.cfg['robot_start'].get('max_start_trials',32)
        status='sampled arm limits'
        for trial in range(trials):
            if trial==0 and self.initial_arm_limit_invalid:continue
            if trial:
                for name in ARM_NAMES:
                    i=self.names.index(name);delta=np.radians(self.cfg['robot_start']['arm_variation_deg'])
                    q[i]=rng.uniform(max(nominal[name]-delta,properties['lower'][i]),min(nominal[name]+delta,properties['upper'][i]))
            candidate=q[self.arm_idx]
            valid,status=self.planner.valid_start(candidate)
            if valid:
                self.robot.set_joint_positions(q);self.robot.set_joint_velocities(np.zeros(len(q)))
                indices=np.array([self.names.index(name) for name in original])
                self.robot.apply_action(ArticulationAction(joint_positions=q[indices],joint_indices=indices))
                self.sample['requested_initial_joints']=original
                self.sample['initial_joints']={name:float(q[self.names.index(name)]) for name in original}
                self.sample['start_trials']=trial+1
                save_json(self.folder/'sample.json',self.sample)
                self.commanded_arm=candidate.copy()
                return
        raise RuntimeError(f'No collision-free arm start in {trials} trials: {status}')

    def current_arm(self):return np.asarray(self.robot.get_joint_positions())[self.arm_idx]
    def bin_pose(self):
        p,q=self.bin.get_world_poses();return np.r_[np.asarray(p)[0],np.asarray(q)[0]]
    def part_poses(self):
        p,q=self.parts.get_world_poses();return np.c_[np.asarray(p),np.asarray(q)]
    def contacts(self):
        forces=self.bin.get_contact_force_matrix(dt=1/60)
        if forces is None:raise RuntimeError('Contact force reporting unavailable')
        magnitude=np.linalg.norm(np.asarray(forces).reshape(-1,4,3),axis=-1).sum(axis=0)
        return np.array([magnitude[:2].sum(),magnitude[2:].sum()])

    def camera_pose(self,name):
        prim=self.world.stage.GetPrimAtPath(self.cameras[name].prim_path)
        matrix=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
        return pose_array(matrix)

    def check_head_view(self):
        # Project the whole bin, not just its center. Camera local forward is -Z.
        camera=self.cameras['head'];prim=self.world.stage.GetPrimAtPath(camera.prim_path)
        matrix=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
        import cv2
        g=self.sample['geometry'];corners=np.array([[x,y,z,1] for x in [g['low'][0],g['high'][0]] for y in [g['low'][1],g['high'][1]] for z in [g['low'][2],g['high'][2]]])
        points=(np.linalg.inv(matrix)@transform(self.bin_pose()[:3],self.bin_pose()[3:])@corners.T).T[:,:3]*[1,-1,-1]
        from capture import lens_calibration
        calibration=lens_calibration(camera,self.world.stage)
        pixels=cv2.projectPoints(points,np.zeros(3),np.zeros(3),np.array(calibration['K']),np.array(calibration['distortion']))[0].reshape(-1,2)
        depth=points[:,2]
        width,height=camera.get_resolution();border=self.cfg['validation']['head_border_pixels']
        save_json(self.folder/'head_view_check.json',{'pixel_min':pixels.min(0).tolist(),'pixel_max':pixels.max(0).tolist(),'minimum_depth':float(depth.min()),'resolution':[width,height]})
        if np.any(depth<=.1) or np.any(depth>=1.) or np.any(pixels<[border,border]) or np.any(pixels>[width-border,height-border]):
            raise RuntimeError('Sampled head view crops the bin')

    def step(self,q=None,v=None):
        if q is not None:
            self.commanded_arm=np.asarray(q).copy();self.commanded_arm_velocity=np.zeros(14) if v is None else np.asarray(v).copy()
            self.robot.apply_action(ArticulationAction(joint_positions=self.commanded_arm,joint_velocities=self.commanded_arm_velocity,joint_indices=self.arm_idx))
        self.world.step(render=False);self.tick+=1
        if self.recording:
            contacts=self.arm_contacts.get_contact_force_matrix(dt=1/60)
            if contacts is None:raise RuntimeError('Unintended-contact sensor unavailable')
            self.pending_unintended_force=max(self.pending_unintended_force,float(np.max(np.linalg.norm(np.asarray(contacts),axis=-1))))
        if self.tick%2==0:
            self.world.physics_sim_view.update_articulations_kinematic()
            omni.physx.get_physx_interface().update_transformations(True,True,False)
            if self.recording:self.capture()

    def hold(self,seconds):
        q=self.current_arm()
        for _ in range(round(seconds*60)):self.step(q)

    def open_close(self,action,seconds):
        self.ctrl._init_grippers()
        for i,right in enumerate([False,True]):
            self.robot.apply_action(self.ctrl._get_gripper_action(action,right))
            self.gripper_command[i]=40. if action=='open' else -5.
        self.hold(seconds)

    def execute(self,path,phase):
        self.phase=phase
        positions,velocities=path
        started=time.monotonic()
        self.planner.validate_positions(positions)
        print(f'Executing {phase}: {len(positions)} physics steps',flush=True)
        for q,v in zip(positions,velocities):self.step(q,v)
        error=float(np.max(np.abs(self.current_arm()-positions[-1])))
        self.max_tracking_error=max(self.max_tracking_error,error)
        if error>self.cfg['validation']['max_tracking_error_rad']:raise RuntimeError(f'Excessive joint tracking error in {phase}: {error}')
        self.timings['physics_seconds']+=time.monotonic()-started

    def begin_recording(self):
        self.file=h5py.File(self.folder/'motion.hdf5','x')
        self.file.attrs.update(schema='g2_randomized_loaded_bin_v1',fps=30,success=False,quaternion_order='wxyz',configuration_json=json.dumps(self.cfg),sample_json=json.dumps(self.sample),
            scenario_id=self.sample.get('scenario_id','ungrouped'),bin_family=self.sample['family'])
        text=h5py.string_dtype()
        height_cm=self.cfg['task']['lift_height_m']*100
        self.file.create_dataset('instruction',data=f'Grasp the loaded container with both hands and lift it vertically by {height_cm:g} centimetres, keeping the loose parts inside.',dtype=text)
        for key,data in [('joint_names',self.names),('arm_joint_names',self.arm_names),('part_names',self.part_names)]:self.file.create_dataset(key,data=data,dtype=text)
        shapes={'timestamp':(),'source_sim_timestamp':(),'state/joint/position':(len(self.names),),'state/joint/velocity':(len(self.names),),'action/arm_position':(14,),'action/arm_velocity':(14,),'action/gripper_velocity':(2,),'state/bin/pose':(7,),'state/parts/pose':(len(self.part_names),7),'state/hand_bin_contact_force':(2,),'state/tcp_pose':(2,7),'state/unintended_contact_force':()}
        for name in self.cameras:shapes['state/camera/'+name+'/pose']=(7,)
        self.datasets={key:self.file.create_dataset(key,(0,)+shape,maxshape=(None,)+shape,dtype='float64' if 'timestamp' in key else 'float32',chunks=True,compression='gzip') for key,shape in shapes.items()}
        self.datasets['phase']=self.file.create_dataset('phase',(0,),maxshape=(None,),dtype=text)
        self.start_time=float(self.world.current_time);self.recording=True

    def capture(self):
        joints=self.robot.get_joint_positions()
        values={'timestamp':float(self.world.current_time)-self.start_time,'source_sim_timestamp':float(self.world.current_time),'state/joint/position':joints,'state/joint/velocity':self.robot.get_joint_velocities(),'action/arm_position':self.commanded_arm,'action/arm_velocity':self.commanded_arm_velocity,'action/gripper_velocity':self.gripper_command,'state/bin/pose':self.bin_pose(),'state/parts/pose':self.part_poses(),'state/hand_bin_contact_force':self.contacts(),'state/tcp_pose':np.array([pose_array(self.planner.tcp(right)) for right in [False,True]]),'phase':self.phase}
        for name in self.cameras:values['state/camera/'+name+'/pose']=self.camera_pose(name)
        values['state/unintended_contact_force']=self.pending_unintended_force
        self.pending_unintended_force=0.
        for key,value in values.items():
            ds=self.datasets[key];ds.resize(self.frames+1,axis=0);ds[self.frames]=value
        self.frames+=1
        if self.frames%60==0:print(f'Recorded {self.frames} numeric frames; phase={self.phase}',flush=True)

    def run(self):
        task=self.cfg['task']
        if task.get('recovery_planner'):
            return self.run_recovery()
        left,right=grasp_transforms(transform(self.initial_bin_pose[:3],self.initial_bin_pose[3:]),task,self.sample['geometry'])
        save_json(self.folder/'grasps.json',{'bin_start_pose':self.initial_bin_pose.tolist(),'world_left':left.tolist(),'world_right':right.tolist()})
        pre_left=left.copy();pre_right=right.copy()
        for target in [pre_left,pre_right]:target[2,3]+=task['approach_clearance_m']
        save_json(self.folder/'grasps.json',{'bin_start_pose':self.initial_bin_pose.tolist(),'world_left':left.tolist(),'world_right':right.tolist(),
            'pregrasp_left':pre_left.tolist(),'pregrasp_right':pre_right.tolist(),'approach_clearance_m':task['approach_clearance_m']})
        started=time.monotonic();goal=self.planner.solve_pair(pre_left,pre_right,self.current_arm())
        approach=self.planner.approach(goal)
        self.timings['planning_seconds']+=time.monotonic()-started
        self.begin_recording()
        try:
            self.execute(approach,'approach')
            started=time.monotonic();descend=self.planner.cartesian_path(self.planner.tcp(False),self.planner.tcp(True),left,right,task['descend_duration_s'])
            self.timings['planning_seconds']+=time.monotonic()-started
            self.execute(descend,'descend');self.phase='grasp';self.open_close('close',.6)
            L0=self.planner.tcp(False);R0=self.planner.tcp(True);L1=L0.copy();R1=R0.copy()
            L1[2,3]+=task['lift_height_m'];R1[2,3]+=task['lift_height_m']
            started=time.monotonic();lift=self.planner.cartesian_path(L0,R0,L1,R1,task['lift_duration_s'],knots=101)
            self.timings['planning_seconds']+=time.monotonic()-started
            self.execute(lift,'lift')
            self.phase='hold';self.hold(task['hold_duration_s']);self.recording=False
            self.planner.validate_positions(self.file['state/joint/position'][:][:,self.arm_idx])
            from validation import validate_motion
            result=validate_motion(self.file,self.cfg,self.part_boundary,self.max_tracking_error)
            result['physical_grasp']=True
            self.file.attrs['success']=bool(result['success']);save_json(self.folder/'physics_result.json',result)
            if not result['success']:raise RuntimeError('Physical lift failed: '+', '.join(result['failures']))
        finally:
            self.file.flush();self.file.close();self.file=None

    def run_recovery(self):
        from recovery_motion import preflight,correct_lift_height
        task=self.cfg['task'];settings=task['recovery_planner']
        started=time.monotonic()
        approach,descend,lift=preflight(self)
        self.timings['planning_seconds']+=time.monotonic()-started
        self.begin_recording()
        try:
            self.execute(approach,'approach')
            self.execute(descend,'descend')
            self.phase='grasp';self.open_close('close',settings['grip_settle_s'])
            self.execute(lift,'lift')
            if settings.get('lift_feedback_max_extra_m',0):correct_lift_height(self)
            self.phase='hold';self.hold(task['hold_duration_s']);self.recording=False
            self.planner.validate_positions(self.file['state/joint/position'][:][:,self.arm_idx])
            from validation import validate_motion
            result=validate_motion(self.file,self.cfg,self.part_boundary,self.max_tracking_error)
            result['physical_grasp']=True;result['planner_strategy']='full_path_preflight_v1'
            self.file.attrs['success']=bool(result['success'])
            save_json(self.folder/'physics_result.json',result)
            if not result['success']:raise RuntimeError('Physical lift failed: '+', '.join(result['failures']))
        finally:
            self.file.flush();self.file.close();self.file=None
