"""Launch the native LeRobot trainer with local TensorBoard scalars."""

import logging
import os

from lerobot.scripts.lerobot_train import main
from lerobot.utils.logging_utils import MetricsTracker
from torch.utils.tensorboard import SummaryWriter


if __name__ == "__main__":
    original_factory = logging.getLogRecordFactory()
    with SummaryWriter(os.environ["G2_PI05_TENSORBOARD"]) as writer:
        def record_metrics(*args, **kwargs):
            record = original_factory(*args, **kwargs)
            if isinstance(record.msg, MetricsTracker):
                metrics = record.msg.to_dict()
                step = metrics.pop("steps")
                for key, value in metrics.items():
                    writer.add_scalar(f"train/{key}", value, step)
            return record

        logging.setLogRecordFactory(record_metrics)
        try:
            main()
        finally:
            logging.setLogRecordFactory(original_factory)
