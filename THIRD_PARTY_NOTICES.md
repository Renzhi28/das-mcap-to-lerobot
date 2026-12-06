# Sources and attribution

This project adapts the sequential MCAP/H264 reader and synchronization approach
from a modified DAS datakit conversion pipeline (`convert_dataset.py`).
The DAS tree is distributed under the MIT license, reproduced in LICENSE:
Copyright (c) 2025 genrobot.ai.

The upstream DAS project is https://github.com/genrobot-ai/das-datakit.
The adapted pipeline includes additions that are not identical to upstream.
The reader in `src/das_mcap_to_lerobot/reader.py` was extracted from that
implementation; the standalone trajectory, storage, CLI and validation modules
were implemented for this project.

LeRobot storage schemas were checked against the public Apache-2.0 reference
implementation at https://github.com/huggingface/lerobot/tree/v0.4.4 and its
`src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py` migration script.
LeRobot source is not vendored here. LeRobot and its dependencies retain their
respective licenses.
