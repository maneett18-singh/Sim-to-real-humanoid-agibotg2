"""Paired cuRobo IK/planning and smooth timing from the proven collector."""
import copy
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp
from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.geom.types import WorldConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.wrap.reacher.motion_gen import MotionGen,MotionGenConfig,MotionGenPlanConfig
from curobo.wrap.reacher.ik_solver import IKSolver,IKSolverConfig
from curobo.util_file import get_robot_configs_path,join_path,load_yaml
from geometry import transform


class MotionPlanner:
    def __init__(self,collector,obstacles):
        self.collector=collector
        self.cfg=collector.cfg['task']
        self.tensor=TensorDeviceType()
        self.base=transform(*collector.robot.get_world_pose())
        self.inverse_base=np.linalg.inv(self.base)
        robot_cfg=copy.deepcopy(load_yaml(join_path(get_robot_configs_path(),'G2_omnipicker_fixed_dual.yml'))['robot_cfg'])
        q=collector.robot.get_joint_positions()
        for name in robot_cfg['kinematics']['lock_joints']:
            if name in collector.names:robot_cfg['kinematics']['lock_joints'][name]=float(q[collector.names.index(name)])
        cuboids={}
        for obj in obstacles:
            # Fixed base/wheel-floor contact is intentional. Arms remain above the table.
            if obj['name']=='Ground':continue
            pose=(self.inverse_base@np.r_[obj['position'],1])[:3]
            cuboids[obj['name']]={'dims':obj['dims'],'pose':pose.tolist()+[1.,0.,0.,0.]}
        self.world=WorldConfig.from_dict({'cuboid':cuboids})
        self.cuboids=cuboids
        validation_cfg=copy.deepcopy(robot_cfg)
        recovery=self.cfg.get('recovery_planner')
        if recovery:
            # Plan inside the real joint limits, leaving room for loaded-arm
            # tracking error. Physical validation below retains original limits.
            robot_cfg['kinematics']['cspace']['position_limit_clip']=recovery.get('joint_limit_headroom_rad',.02)
        self.ik=IKSolver(IKSolverConfig.load_from_robot_config(robot_cfg,world_model=self.world,tensor_args=self.tensor,num_seeds=32,use_cuda_graph=False,self_collision_check=True,self_collision_opt=True,position_threshold=.002,rotation_threshold=.03,regularization=True,collision_checker_type=CollisionCheckerType.PRIMITIVE))
        self.validation_ik=(IKSolver(IKSolverConfig.load_from_robot_config(validation_cfg,
            world_model=self.world,tensor_args=self.tensor,num_seeds=1,use_cuda_graph=False,
            self_collision_check=True,self_collision_opt=True,collision_checker_type=CollisionCheckerType.PRIMITIVE))
            if recovery else self.ik)
        self.names=list(self.ik.joint_names)
        self.fk=CudaRobotModel(RobotConfig.from_dict(robot_cfg,self.tensor).kinematics)
        assert set(self.names)==set(collector.arm_names)
        approach=copy.deepcopy(cuboids)
        b=collector.initial_bin_pose
        g=collector.sample['geometry'];mid=(np.array(g['low'])+g['high'])/2
        center=(self.inverse_base@transform(b[:3],b[3:])@np.r_[mid,1])[:3]
        approach['LoadedBin']={'dims':g['dimensions'],'pose':center.tolist()+b[3:].tolist()}
        self.motion=MotionGen(MotionGenConfig.load_from_robot_config(robot_cfg,world_model=WorldConfig.from_dict({'cuboid':approach}),tensor_args=self.tensor,use_cuda_graph=False,num_trajopt_seeds=4,num_graph_seeds=4,num_ik_seeds=32,interpolation_dt=1/60,trajopt_tsteps=40,collision_checker_type=CollisionCheckerType.PRIMITIVE,collision_cache={'obb':32}))

    def valid_start(self,q):
        state=JointState.from_position(self.tensor.to_device(self.ordered(q)).reshape(1,-1),joint_names=self.names)
        valid,status=self.motion.check_start_state(state)
        return bool(valid),str(status)

    def update_bin_pose(self,pose):
        cuboids=copy.deepcopy(self.cuboids)
        g=self.collector.sample['geometry'];mid=(np.array(g['low'])+g['high'])/2
        center=(self.inverse_base@transform(pose[:3],pose[3:])@np.r_[mid,1])[:3]
        cuboids['LoadedBin']={'dims':g['dimensions'],'pose':center.tolist()+pose[3:].tolist()}
        self.motion.update_world(WorldConfig.from_dict({'cuboid':cuboids}))

    def validate_positions(self,positions):
        # Check every 60 Hz command, and later every measured 30 Hz state.
        # The bin is excluded here because fingertip/rim contact is intentional.
        for start in range(0,len(positions),128):
            q=np.array([self.ordered(row) for row in positions[start:start+128]])
            state=JointState.from_position(self.tensor.to_device(q),joint_names=self.names)
            if not bool(self.validation_ik.check_constraints(state).feasible.all()):
                raise RuntimeError('Arm trajectory violates a joint, self-collision or environment constraint')

    def ordered(self,q):return np.asarray(q)[[self.collector.arm_names.index(n) for n in self.names]]
    def canonical(self,q):return np.asarray(q)[[self.names.index(n) for n in self.collector.arm_names]]

    def pose(self,matrix):
        local=self.inverse_base@matrix
        return Pose(position=self.tensor.to_device(local[:3,3]).reshape(1,3),quaternion=self.tensor.to_device(np.roll(Rotation.from_matrix(local[:3,:3]).as_quat(),1)).reshape(1,4))

    def tcp(self,right):
        q=self.tensor.to_device(self.ordered(self.collector.current_arm())).reshape(1,-1)
        link=self.fk.get_state(q).link_poses['gripper_r_center_link' if right else 'gripper_l_center_link']
        return self.base@transform(link.position.detach().cpu().numpy().reshape(3),link.quaternion.detach().cpu().numpy().reshape(4))

    def solve_pair(self,left,right,seed,local=False):
        q=self.tensor.to_device(self.ordered(seed)).reshape(1,-1)
        def solve(seed_count,return_count):
            options={}
            if local and self.cfg.get('recovery_planner'):
                # Explicitly setting num_seeds matters: without it cuRobo
                # fills missing seeds up to its configured default of 32.
                return_count=min(return_count,seed_count)
                options['num_seeds']=seed_count
            result=self.ik.solve_single(self.pose(right),link_poses={'gripper_l_center_link':self.pose(left)},retract_config=q,seed_config=q.reshape(1,1,-1).repeat(1,seed_count,1),return_seeds=return_count,**options)
            candidates=result.solution.reshape(-1,len(self.names)).detach().cpu().numpy()
            valid=result.success.reshape(-1).detach().cpu().numpy().astype(bool)
            distance=np.max(np.abs(candidates-self.ordered(seed)),axis=1)
            distance[~valid]=np.inf
            i=int(np.argmin(distance))
            return float(distance[i]),candidates[i]
        recovery_local=local and self.cfg.get('recovery_planner')
        distance,candidate=solve(1 if recovery_local else 32 if local else 1,1 if recovery_local else 8)
        if local and distance>.15:
            for _ in range(1 if recovery_local else 3):
                new_distance,new_candidate=solve(16 if recovery_local else 1,16 if recovery_local else 32)
                if new_distance<distance:distance,candidate=new_distance,new_candidate
                if distance<=.15:break
        if not np.isfinite(distance):raise RuntimeError('Paired IK failed for sampled bin pose')
        if local and distance>.15:raise RuntimeError(f'IK branch jump {distance:.4f} rad exceeds 0.15 rad')
        return self.canonical(candidate)

    def approach_candidates(self,left,right,seed,count):
        # Distinct seeds explore elbow configurations. Repeating the same seed
        # 32 times does not deliberately provide that diversity.
        base=self.ordered(seed)
        rng=np.random.RandomState(self.collector.sample['seed']%(2**32))
        seeds=np.repeat(base[None,:],32,axis=0)
        seeds[1:16]+=rng.normal(0,.35,seeds[1:16].shape)
        seeds[16:]+=rng.normal(0,.8,seeds[16:].shape)
        if self.cfg.get('recovery_planner',{}).get('use_successful_joint_seeds',True):
            from recovery_motion import successful_joint_seeds
            references=successful_joint_seeds(self.collector,self.names)
            seeds[1:1+len(references)]=references
        props=self.collector.robot.dof_properties
        low=self.ordered(props['lower'][self.collector.arm_idx])
        high=self.ordered(props['upper'][self.collector.arm_idx])
        seeds=np.clip(seeds,low,high)
        q=self.tensor.to_device(base).reshape(1,-1)
        result=self.ik.solve_single(self.pose(right),link_poses={'gripper_l_center_link':self.pose(left)},
            retract_config=q,seed_config=self.tensor.to_device(seeds[None,:,:]),return_seeds=32)
        solutions=result.solution.reshape(-1,len(self.names)).detach().cpu().numpy()
        valid=result.success.reshape(-1).detach().cpu().numpy().astype(bool)
        solutions=solutions[valid]
        if not len(solutions):return []
        order=np.argsort(np.max(np.abs(solutions-base),axis=1));selected=[]
        for candidate in solutions[order]:
            if any(np.max(np.abs(candidate-old))<.08 for old in selected):continue
            selected.append(candidate)
            if len(selected)>=count:break
        return [self.canonical(q) for q in selected]

    def approach(self,goal):
        start=JointState.from_position(self.tensor.to_device(self.ordered(self.collector.current_arm())).reshape(1,-1),joint_names=self.names)
        target=JointState.from_position(self.tensor.to_device(self.ordered(goal)).reshape(1,-1),joint_names=self.names)
        result=self.motion.plan_single_js(start,target,MotionGenPlanConfig(max_attempts=12,enable_graph=True,enable_graph_attempt=2))
        if not bool(result.success.reshape(-1)[0]):raise RuntimeError('Collision-aware approach failed: '+str(result.status))
        traj=result.get_interpolated_plan()
        q=np.array([self.canonical(row) for row in traj.position.detach().cpu().numpy()])
        original=np.arange(len(q))/60
        duration=max(original[-1],2.5)
        samples=np.linspace(0,original[-1],round(duration*60)+1)
        positions=np.stack([np.interp(samples,original,q[:,i]) for i in range(14)],axis=-1)
        return positions,np.gradient(positions,1/60,axis=0)

    def cartesian_path(self,left0,right0,left1,right1,duration,knots=41,seed=None):
        rotations=[Slerp([0,1],Rotation.from_matrix([a[:3,:3],b[:3,:3]])) for a,b in [(left0,left1),(right0,right1)]]
        q=self.collector.current_arm() if seed is None else np.asarray(seed).copy()
        configs=[q]
        for u in np.linspace(0,1,knots)[1:]:
            s=10*u**3-15*u**4+6*u**5
            targets=[]
            for a,b,rotation in zip([left0,right0],[left1,right1],rotations):
                target=np.eye(4)
                target[:3,3]=a[:3,3]+s*(b[:3,3]-a[:3,3])
                target[:3,:3]=rotation(s).as_matrix()
                targets.append(target)
            q=self.solve_pair(*targets,q,local=True)
            configs.append(q)
        spline=CubicSpline(np.linspace(0,duration,knots),configs,axis=0,bc_type=((1,np.zeros(14)),(1,np.zeros(14))))
        times=np.linspace(0,duration,round(duration*60)+1)
        scale=max(1.,float(np.max(np.abs(spline(times,1))))/self.cfg['joint_velocity_limit_rad_s'],np.sqrt(float(np.max(np.abs(spline(times,2))))/self.cfg['joint_acceleration_limit_rad_s2']),(float(np.max(np.abs(spline(times,3))))/self.cfg['joint_jerk_limit_rad_s3'])**(1/3))
        if duration*scale>self.cfg['maximum_segment_duration_s']:raise RuntimeError('Smooth segment exceeds configured duration limit')
        if scale>1.01:
            duration*=scale*1.02
            spline=CubicSpline(np.linspace(0,duration,knots),configs,axis=0,bc_type=((1,np.zeros(14)),(1,np.zeros(14))))
            times=np.linspace(0,duration,round(duration*60)+1)
        return spline(times),spline(times,1)
