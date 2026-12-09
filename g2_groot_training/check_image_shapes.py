"""CPU regression check for mixed-aspect camera preprocessing; no model loaded."""
import json
from pathlib import Path
from types import SimpleNamespace
from checkpoint_inputs import prepare_checkpoint

import av
import torch
import yaml

from transformers import AutoProcessor
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

ROOT = Path(__file__).resolve().parent


def main():
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
    views = ['head', 'wrist_left', 'wrist_right']
    images = {}
    for view in views:
        path = ROOT / cfg['train_data'] / 'videos/chunk-000' / f'observation.images.{view}' / 'episode_000000.mp4'
        with av.open(str(path)) as video:
            images[view] = [next(video.decode(video=0)).to_image()]
    loaded = AutoProcessor.from_pretrained(
        str(prepare_checkpoint(ROOT, cfg)),
        local_files_only=True,
        transformers_loading_kwargs={'local_files_only': True},
    )
    assert loaded.letter_box_transform is True
    transforms = (loaded.train_image_transform, loaded.eval_image_transform)
    # Run the real processor's cross-view replay and stacking code, stopping
    # immediately before the expensive VLM/tokenizer stage.
    processor = SimpleNamespace(
        use_albumentations=True,
        _apply_vlm_processing=lambda stacked_images, language: stacked_images,
    )
    results = {}
    for name, transform in zip(['train', 'eval'], transforms):
        stacked = Gr00tN1d7Processor._get_vlm_inputs(
            processor, views, images, None, transform, 'Lift the bin'
        )
        assert stacked.shape == (3, 3, 256, 256), stacked.shape
        assert stacked.dtype == torch.uint8
        results[name] = list(stacked.shape)
    results['native_sizes_wh'] = {key: list(value[0].size) for key, value in images.items()}
    results['loaded_processor_letterbox'] = loaded.letter_box_transform
    (ROOT / 'image_shape_checks.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
