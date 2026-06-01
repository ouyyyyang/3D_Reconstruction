#!/bin/bash
cd /root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape
export HY3DGEN_MODELS=/root/autodl-tmp/cv
export HF_HUB_OFFLINE=1
export PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES=2
exec ../.venv/bin/python main.py -c configs/abo_dit_mv_train.yaml --output_dir output_folder/abo_mv_v1 -u 8 -ng 1
