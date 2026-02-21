#!/usr/bin/env python3
"""Fix the v24 notebook: update checkpoint download to use HuggingFace."""
import json

nb = json.load(open('v24_motionbert_finetune.ipynb'))

new_setup = '''# Install dependencies
!pip install -q xgboost

# Clone MotionBERT
import os
if not os.path.exists('MotionBERT'):
    !git clone https://github.com/Walter0807/MotionBERT.git
    !cd MotionBERT && pip install -q -r requirements.txt

# Download pretrained checkpoint from HuggingFace (most reliable)
CKPT_DIR = 'MotionBERT/checkpoint/pretrain'
os.makedirs(CKPT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(CKPT_DIR, 'MB_pretrain.bin')
if not os.path.exists(CKPT_PATH):
    !pip install -q huggingface_hub
    from huggingface_hub import hf_hub_download
    downloaded = hf_hub_download(
        repo_id="walterzhu/MotionBERT",
        filename="checkpoint/pretrain/MB_pretrain.bin",
        local_dir="MotionBERT"
    )
    print(f"Downloaded to: {downloaded}")
    # Verify
    if not os.path.exists(CKPT_PATH):
        import shutil
        shutil.copy(downloaded, CKPT_PATH)

print(f"Checkpoint: {CKPT_PATH}")
print(f"Size: {os.path.getsize(CKPT_PATH) / 1e6:.0f} MB")
print("✅ Setup complete")'''

nb['cells'][2]['source'] = [new_setup]

with open('v24_motionbert_finetune.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('✅ Fixed checkpoint download cell')
