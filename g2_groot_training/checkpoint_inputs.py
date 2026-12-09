"""Local checkpoint view: copy small image settings, symlink original weights."""
import json
from pathlib import Path


def prepare_checkpoint(root, cfg):
    source = (root / cfg['base_model']).resolve()
    target = root / '.runtime/base_checkpoint_images'
    target.mkdir(parents=True, exist_ok=True)
    letterbox = cfg['images']['letter_box_transform']
    for original in source.iterdir():
        destination = target / original.name
        if original.name in ('config.json', 'processor_config.json'):
            settings = json.loads(original.read_text())
            if original.name == 'processor_config.json':
                # Upstream from_pretrained ignores this keyword override;
                # it must be present in the serialized processor settings.
                settings['processor_kwargs']['letter_box_transform'] = letterbox
            else:
                settings['letter_box_transform'] = letterbox
            destination.write_text(json.dumps(settings, indent=2) + '\n')
        elif not destination.is_symlink():
            if destination.exists():
                raise FileExistsError(destination)
            destination.symlink_to(original, target_is_directory=original.is_dir())
    return target
