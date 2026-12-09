"""Cache the official NVIDIA KLT asset and its relative dependencies locally."""
import hashlib
from pathlib import Path
import urllib.parse
import urllib.request
from pxr import Sdf
from common import ROOT, save_json

BASE = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Props/KLT_Bin/'
DESTINATION = ROOT/'assets/nvidia_klt'


def download():
    pending = ['small_KLT.usd']
    visited, rows, builtins = set(), [], []
    while pending:
        relative = pending.pop(0)
        if relative in visited:
            continue
        visited.add(relative)
        path = (DESTINATION/relative).resolve()
        if not path.is_relative_to(DESTINATION.resolve()):
            raise ValueError('Unexpected dependency outside asset folder: '+relative)
        url = urllib.parse.urljoin(BASE, relative)
        if not path.is_file():
            print('Download',url,flush=True)
            path.parent.mkdir(parents=True,exist_ok=True)
            request = urllib.request.Request(url,headers={'User-Agent':'G2 ACT unseen-bin evaluation'})
            with urllib.request.urlopen(request,timeout=90) as response:
                data = response.read()
            path.write_bytes(data)
        rows.append({'path':str(path.relative_to(ROOT)), 'url':url,
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
        if path.suffix.lower() in ['.usd','.usda','.usdc']:
            layer = Sdf.Layer.FindOrOpen(str(path))
            if layer is None:
                raise ValueError('Invalid USD: '+str(path))
            # Reference arcs do not include shader texture attributes. Read
            # typed Asset/AssetArray defaults rather than parsing USD as text.
            dependencies = set(layer.GetExternalReferences())
            def collect_assets(spec_path):
                spec = layer.GetObjectAtPath(spec_path)
                if isinstance(spec,Sdf.AttributeSpec):
                    value = spec.default
                    if isinstance(value,Sdf.AssetPath):
                        dependencies.add(value.path)
                    elif spec.typeName == Sdf.ValueTypeNames.AssetArray and value is not None:
                        dependencies.update(asset.path for asset in value)
            layer.Traverse(Sdf.Path.absoluteRootPath,collect_assets)
            for asset in sorted(dependencies):
                if not asset:
                    continue
                if asset.endswith('.mdl') and '/' not in asset:
                    builtins.append(asset)
                    continue
                if '://' in asset or asset.startswith('/'):
                    raise ValueError('Unexpected external dependency: '+asset)
                joined = urllib.parse.urljoin(relative,asset)
                pending.append(joined)
    save_json(DESTINATION/'sources.json',{'publisher':'NVIDIA',
        'source_documentation':'https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_isaac_randomizers.html',
        'license':'NVIDIA asset terms; not asserted to be CC0', 'files':rows,'builtin_materials':sorted(set(builtins))})
    print('Cached files:',len(rows),flush=True)


if __name__=='__main__':
    download()
