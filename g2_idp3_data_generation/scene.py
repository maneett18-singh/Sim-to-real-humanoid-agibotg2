"""Build an episode USD in its own directory. Source robot/CAD assets stay read-only."""
import json
import math
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,UsdLux,Gf,Sdf,Vt


def material(stage,path,color,roughness=.5,metallic=0.,texture=None):
    mat=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
    if texture:
        reader=UsdShade.Shader.Define(stage,path+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        for key,output,target,kind in [('diff','rgb','diffuseColor',Sdf.ValueTypeNames.Color3f),('rough','r','roughness',Sdf.ValueTypeNames.Float),('nor_gl','rgb','normal',Sdf.ValueTypeNames.Normal3f)]:
            tex=UsdShade.Shader.Define(stage,path+'/'+key);tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(texture['files'][key]['path'])
            tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
            tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if key=='diff' else 'raw')
            if key=='diff':tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color,1))
            if key=='nor_gl':
                tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
                tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
            tex.CreateOutput(output,kind);shader.CreateInput(target,kind).ConnectToSource(tex.ConnectableAPI(),output)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat


def box(stage,path,position,size,mat,collision=True):
    # Mesh boxes have explicit UVs, so wood/paint textures appear in renders.
    vertices=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]]
    faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(vertices));mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr(np.array(faces).reshape(-1).tolist());mesh.CreateSubdivisionSchemeAttr('none')
    mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float,position)));mesh.AddScaleOp().Set(Gf.Vec3d(*map(float,size)))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray([(0,0),(1,0),(1,1),(0,1)]*6))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
        mesh.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.001)
        mesh.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
    return {'name':path.rsplit('/',1)[-1],'position':list(position),'dims':list(size)}


def build_scene(folder,cfg,sample,runtime,assets):
    folder=Path(folder);path=folder/'scene.usda'
    stage=Usd.Stage.CreateNew(str(path));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    root=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(root.GetPrim())
    a=cfg['appearance'];top=a['table_top_m'];w,d,t=sample['table_size_m']
    surface=sample['table_surface']
    colors={'wood':[.45,.27,.12],'metal':[.45,.47,.49],'laminate':[.65,.65,.62],'rubber':[.025,.025,.025]}
    texture=assets.get(cfg['lighting']['texture_ids'].get('wood')) if surface=='wood' else None
    table_mat=material(stage,'/World/Materials/Table',colors[surface],.25 if surface=='metal' else .6,.85 if surface=='metal' else 0,texture)
    frame_mat=material(stage,'/World/Materials/Frame',[.08,.09,.1],.35,.7)
    obstacles=[box(stage,'/World/Table',[.04,0,top-t/2],[w,d,t],table_mat)]
    for i,(x,y) in enumerate([(x,y) for x in [-w/2+.055,w/2-.055] for y in [-d/2+.055,d/2-.055]]):
        obstacles.append(box(stage,f'/World/Leg{i}',[.04+x,y,(top-t)/2],[.055,.055,top-t],frame_mat))
    if sample['table_style']=='workbench':
        for sign in [-1,1]:obstacles.append(box(stage,f'/World/Brace{sign+1}',[.04,sign*(d/2-.055),.15],[w-.11,.04,.05],frame_mat))
    floor=material(stage,'/World/Materials/Floor',sample['floor_color'],.8)
    wall=material(stage,'/World/Materials/Wall',sample['wall_color'],.8,texture=assets.get(cfg['lighting']['texture_ids'].get('wall')))
    obstacles.append(box(stage,'/World/Ground',[0,0,-.025],[10,10,.05],floor))
    obstacles.append(box(stage,'/World/BackWall',[2,0,1.5],[.08,6,3],wall))
    for sign in [-1,1]:obstacles.append(box(stage,f'/World/SideWall{sign+1}',[0,sign*2.5,1.5],[4,.08,3],wall))
    bin_xform=UsdGeom.Xform.Define(stage,'/World/LoadedBin')
    bin_xform.GetPrim().GetReferences().AddReference(sample['geometry']['asset'])
    bin_xform.ClearXformOpOrder() # NVIDIA authors root ops; override their order locally.
    bin_xform.AddTranslateOp().Set(Gf.Vec3d(*sample['bin_position_m']));bin_xform.AddRotateZOp().Set(sample['bin_yaw_deg'])
    bin_xform.AddScaleOp().Set(Gf.Vec3f(*sample['geometry']['scale']))
    mass=UsdPhysics.MassAPI.Apply(bin_xform.GetPrim())
    mass.CreateMassAttr(sample['bin_mass_kg']);mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(float('-inf')))
    bin_material=material(stage,'/World/Materials/Bin',sample['bin_color'],sample['bin_roughness'])
    if sample['family']=='original':UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim('/World/LoadedBin/Visual')).Bind(bin_material)
    for prim in Usd.PrimRange(bin_xform.GetPrim()):
        if prim.IsA(UsdLux.DomeLight):prim.SetActive(False)
    for i,part in enumerate(sample['parts']):
        prim=UsdGeom.Xform.Define(stage,f'/World/Parts/Part_{i:02d}')
        prim.GetPrim().GetReferences().AddReference(str(Path(runtime)/'assets/part.usdc'))
        angle=math.radians(sample['bin_yaw_deg']);x,y=part['xy_m'];base=sample['bin_position_m']
        prim.AddTranslateOp().Set(Gf.Vec3d(base[0]+math.cos(angle)*x-math.sin(angle)*y,base[1]+math.sin(angle)*x+math.cos(angle)*y,base[2]+part['z_m']))
        prim.AddRotateZOp().Set(sample['bin_yaw_deg']+part['yaw_deg'])
        UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(cfg['parts']['mass_kg'])
    for i,clutter in enumerate(sample['clutter']):
        obstacles.append(box(stage,f'/World/Clutter{i}',clutter['position'],clutter['dims'],frame_mat))
    dome=UsdLux.DomeLight.Define(stage,'/World/Dome');dome.CreateIntensityAttr(sample['dome_intensity'])
    if sample['hdri_id']:
        dome.CreateTextureFileAttr(assets[sample['hdri_id']]['files']['hdri']['path'])
    UsdGeom.Xformable(dome).AddRotateZOp().Set(sample['dome_rotation_deg'])
    light=UsdLux.RectLight.Define(stage,'/World/AreaLight');light.CreateIntensityAttr(sample['area_intensity'])
    size=cfg['lighting'].get('area_size_m',[1.5,1.5])
    light.CreateWidthAttr(size[0]);light.CreateHeightAttr(size[1]);light.CreateEnableColorTemperatureAttr(True);light.CreateColorTemperatureAttr(sample['temperature_k'])
    x=UsdGeom.Xformable(light);x.AddTranslateOp().Set(Gf.Vec3d(*cfg['lighting'].get('area_position_m',[0,0,2.5])));x.AddRotateXYZOp().Set(Gf.Vec3f(*sample['light_rotation_deg']))
    stage.GetRootLayer().Save()
    (folder/'obstacles.json').write_text(json.dumps(obstacles,indent=2)+'\n')
    return path
