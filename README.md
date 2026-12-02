## Install and train

Python 3.10 or later. Install an appropriate CUDA-enabled PyTorch build for GPU training, then:

```bash
python -m pip install -r requirements.txt
bash run_mtvae.sh /path/to/prepared_data
bash run_rf62.sh /path/to/prepared_data
```

Outputs are generated under `outputs/` and ignored by Git. The trainers generate their own model files, metrics and predictions when run; none are bundled. MT-VAE saves optimizer, sampler, random-generator and EMA state for resuming the same command after interruption.

```bash
python -m mtvae.trainer --data /path/to/prepared_data --output /path/to/output --device cuda --seeds 42 43 44
python -m rf62.trainer --data /path/to/prepared_data --output /path/to/output --seeds 42 43 44
```

For model integration:

```python
import json
from mtvae.model import build_model

config = json.load(open("configs/mtvae.json"))["folds"]["1"]
model = build_model(config, seed=42)
# signals is a prepared float tensor with shape [batch, 3840, 3].
outputs = model(signals)           # training outputs
model.eval()
logits = model.predict_logits(signals)
```

For synthetic smoke checks:

```bash
python -m unittest discover -s tests
```

DAAD dataset should be acquired from University of Toronto group directly.
