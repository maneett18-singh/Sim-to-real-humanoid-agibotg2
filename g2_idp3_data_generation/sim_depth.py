"""Isaac-side head sensor shared by frozen replay and physical policy rollout."""
import json
from pathlib import Path
import numpy as np

class HeadPointCloud:
    def __init__(self,collector,cfg,output,camera_name="head"):
        self.collector=collector;self.cfg=cfg['point_cloud'];self.output=Path(output)
        self.camera_name=camera_name
        self.camera=collector.cameras[camera_name]
        # Native renderer accounts for the authored OpenCV lens distortion.
        # Never use Camera.get_intrinsics_matrix() alone for the distorted image.
        self.camera.attach_annotator('pointcloud',includeUnlabelled=True)
        self.camera.add_distance_to_image_plane_to_frame()
        from pxr import UsdGeom
        self.UsdGeom=UsdGeom
        self.base=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
            collector.world.stage.GetPrimAtPath('/G2'))).T.copy()
        self.base_inverse=np.linalg.inv(self.base)
        self.rng=np.random.RandomState(cfg['seed'])

    def read_raw(self):
        world=np.asarray(self.camera.get_pointcloud(world_frame=True),dtype=np.float32)
        if world.ndim!=2 or world.shape[1]!=3 or not len(world):raise RuntimeError('Head pointcloud annotator returned no data')
        from point_cloud import pose_matrix
        inverse=np.linalg.inv(pose_matrix(self.collector.camera_pose(self.camera_name)))
        # RTX gives world points including lens distortion. Transform to the
        # same optical camera axes used by the official RealSense wrapper.
        optical=(world@inverse[:3,:3].T+inverse[:3,3])*[1,-1,-1]
        return optical.astype(np.float32)

    def read(self):
        from point_cloud import sample_points
        return sample_points(self.read_raw(),self.cfg,self.rng)

    def metadata(self):
        prim=self.collector.world.stage.GetPrimAtPath(self.camera.prim_path)
        lens={}
        for attr in prim.GetAttributes():
            if str(attr.GetName()).startswith('omni:lensdistortion:'):
                value=attr.Get()
                if isinstance(value,(str,int,float,bool)):lens[str(attr.GetName())]=value
                elif value is not None and hasattr(value,'__iter__'):lens[str(attr.GetName())]=list(value)
        return {'camera':self.camera.prim_path,'resolution':list(self.camera.get_resolution()),
            'world_from_base':self.base.tolist(),'authored_lens':lens,
            'point_cloud_frame':'camera_optical','distance_units':'metres',
            'depth_convention':'distance_to_image_plane: optical axis distance',
            'method':'native RTX pointcloud annotator with authored lens distortion',
            'aperture_intrinsics':self.camera.get_intrinsics_matrix().tolist()}

    def snapshot(self,index,points):
        import cv2
        from point_cloud import pose_matrix
        from project import save_json
        depth=np.asarray(self.camera.get_depth()).copy()
        width,height=self.camera.get_resolution()
        if depth.shape!=(height,width):raise ValueError(f'Unexpected depth resolution: {depth.shape}')
        np.save(self.output/f'depth_{index:04d}.npy',depth)
        mm=np.nan_to_num(depth,nan=0.,posinf=0.,neginf=0.)*1000
        cv2.imwrite(str(self.output/f'depth_{index:04d}_mm.png'),np.clip(mm,0,65535).astype('uint16'))
        metadata=self.metadata();lens=metadata['authored_lens'];prefix='omni:lensdistortion:opencvPinhole:'
        K=np.array([[lens[prefix+'fx'],0,lens[prefix+'cx']],[0,lens[prefix+'fy'],lens[prefix+'cy']],[0,0,1.]])
        coeff=np.array([lens.get(prefix+k,0.) for k in ['k1','k2','p1','p2','k3','k4','k5','k6','s1','s2','s3','s4']])
        size=lens.get(prefix+'imageSize',[width,height]);K[0]*=width/size[0];K[1]*=height/size[1]
        camera=points
        pixels,_=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,coeff)
        pixels=np.rint(pixels.reshape(-1,2)).astype(int)
        valid=(camera[:,2]>0)&(pixels[:,0]>=0)&(pixels[:,0]<width)&(pixels[:,1]>=0)&(pixels[:,1]<height)
        pixels=pixels[valid];expected=camera[valid,2]
        observed=depth[pixels[:,1],pixels[:,0]]
        error=np.abs(observed-expected);error=error[np.isfinite(error)]
        if not len(error):raise ValueError('No projected pointcloud pixels match the head depth')
        report={'median_depth_reprojection_error_m':float(np.median(error)),
                'p90_depth_reprojection_error_m':float(np.quantile(error,.9)),
                'valid_reprojections':int(len(error)),'lens_distortion_accounted_for':True}
        save_json(self.output/f'geometry_{index:04d}.json',report)
        if np.median(error)>.01 or np.quantile(error,.9)>.05:raise ValueError(f'Head depth/pointcloud geometry disagreement: {report}')
        canvas=np.full((500,1000,3),255,dtype=np.uint8)
        for column,axes in enumerate([(0,1),(0,2)]):
            nonzero=points[np.linalg.norm(points,axis=1)>0]
            low=nonzero[:,axes].min(0);high=nonzero[:,axes].max(0)+1e-6
            pixels=np.clip((points[:,axes]-low)/(high-low)*470+15,0,499).astype(int)
            for pixel in pixels:cv2.circle(canvas,(int(pixel[0])+column*500,499-int(pixel[1])),1,(150,80,20),-1)
        cv2.imwrite(str(self.output/f'point_cloud_{index:04d}.png'),canvas)


class MultiCameraPointCloud:
    """Each native annotator returns world points using that camera's moving pose.
    Transform all views into the same base frame, then preserve per-view quotas.
    """
    def __init__(self,collector,cfg,output):
        import copy
        self.sensors={};self.last_points={}
        names=cfg['point_cloud']['cameras'];quotas=cfg['point_cloud']['points_per_camera']
        if sum(quotas[n] for n in names)!=cfg['point_cloud']['num_points']:
            raise ValueError('Camera point quotas must sum to num_points')
        for name in names:
            local=copy.deepcopy(cfg);local['point_cloud']['num_points']=quotas[name]
            folder=Path(output)/name;folder.mkdir(exist_ok=True)
            self.sensors[name]=HeadPointCloud(collector,local,folder,camera_name=name)
    def read(self):
        self.last_points={name:sensor.read() for name,sensor in self.sensors.items()}
        return np.concatenate(list(self.last_points.values()),axis=0)
    def snapshot(self,index,points):
        for name,sensor in self.sensors.items():sensor.snapshot(index,self.last_points[name])
    def metadata(self):
        return {'cameras':{name:s.metadata() for name,s in self.sensors.items()},
            'frame':'robot_base','fusion':'512 head + 256 left wrist + 256 right wrist XYZ; no RGB',
            'moving_camera_handling':'Native per-frame world points transformed into the robot base frame'}
    def close(self):
        for sensor in self.sensors.values():
            sensor.camera.detach_annotator('pointcloud')
            sensor.camera.remove_distance_to_image_plane_from_frame()

def make_point_cloud_sensor(collector,cfg,output):
    if cfg['point_cloud'].get('cameras',['head'])==['head']:
        return HeadPointCloud(collector,cfg,output)
    return MultiCameraPointCloud(collector,cfg,output)
