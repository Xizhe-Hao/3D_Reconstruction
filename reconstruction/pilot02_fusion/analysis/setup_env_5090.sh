#!/bin/bash
set -ex
cd /mnt/afs_engine/linrui && . ./env.sh >/dev/null 2>&1
export UV_CACHE_DIR=/mnt/afs_engine/linrui/tools/cache/uv
export HF_HOME=/mnt/afs_engine/linrui/sensor_recon/.cache/huggingface
cd /mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction
TI=https://download.pytorch.org/whl/cu128
[ -x .venv-mvtracker/bin/python ] || uv venv .venv-mvtracker --python 3.10
uv pip install --python .venv-mvtracker/bin/python torch==2.7.1 torchvision --index-url $TI
uv pip install --python .venv-mvtracker/bin/python -r submodule/mvtracker/requirements.txt gradio rerun-sdk==0.21.0 --index-strategy unsafe-best-match --extra-index-url $TI
[ -x .venv-da3/bin/python ] || uv venv .venv-da3 --python 3.12
uv pip install --python .venv-da3/bin/python torch==2.7.1 torchvision==0.22.1 xformers==0.0.31.post1 --index-url $TI
uv pip install --python .venv-da3/bin/python -e submodule/depth-anything-3 addict ruamel.yaml pytz sniffio --index-strategy unsafe-best-match --extra-index-url $TI
.venv-mvtracker/bin/python -c "import torch;print('mvt torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_capability(0))"
.venv-da3/bin/python -c "import torch,depth_anything_3;print('da3 torch',torch.__version__,torch.cuda.is_available())"
.venv-mvtracker/bin/python scripts/download_assets.py
.venv-da3/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/DA3-GIANT', revision='7cd62ae9315b9dff094d2d300e4ad012640607dd', local_dir='outputs/models/DA3-GIANT', allow_patterns=['config.json','model.safetensors'])"
ls -la outputs/models/DA3-GIANT submodule/mvtracker/checkpoints
echo ENV_DONE
