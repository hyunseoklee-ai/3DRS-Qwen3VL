import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vggt'))

import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json_path', type=str, default=None,
                        help='Path to a JSON file (e.g. scan2cap_train_mini.json). '
                             'If provided, only extract features for images referenced in this file.')
    parser.add_argument('--num_frames', type=int, default=32)
    parser.add_argument('--root_dir', type=str, default='/home/hyunseoki/3DRS/data/posed_images/posed_images')
    parser.add_argument('--save_dir', type=str, default='/home/hyunseoki/3DRS/data/posed_images_3d_feature_vggt')
    parser.add_argument('--checkpoint', type=str, default='/home/hyunseoki/3DRS/checkpoints/model.pt')
    return parser.parse_args()


def build_scene_images_from_json(json_path):
    """Parse JSON and return a dict mapping scene_name -> sorted list of unique image filenames."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    scene_images = defaultdict(set)
    for item in data:
        for img_path in item['images']:
            parts = img_path.split('/')
            scene = parts[2]   # scannet/posed_images/<scene>/<filename>
            fname = parts[3]
            scene_images[scene].add(fname)

    return {scene: sorted(fnames) for scene, fnames in scene_images.items()}


def main():
    args = parse_args()

    # Device and dtype
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        dev_capability = torch.cuda.get_device_capability(torch.cuda.current_device())
        dtype = torch.bfloat16 if dev_capability[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    # Load model
    model = VGGT()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    msg = model.load_state_dict(checkpoint)
    print('loading status:', msg)
    model = model.to(device).eval()

    root_dir = args.root_dir
    root_save_3d_feature = args.save_dir
    os.makedirs(root_save_3d_feature, exist_ok=True)

    num_frames_to_sample = args.num_frames

    # Determine which scenes/images to process
    if args.json_path is not None:
        print(f"Using images from JSON: {args.json_path}")
        scene_image_map = build_scene_images_from_json(args.json_path)
        scene_list = sorted(scene_image_map.keys())
    else:
        scene_image_map = None
        scene_list = os.listdir(root_dir)

    for scene in tqdm(scene_list):
        scene_dir = os.path.join(root_dir, scene)
        if not os.path.isdir(scene_dir):
            continue

        scene_save_dir = os.path.join(root_save_3d_feature, scene)
        os.makedirs(scene_save_dir, exist_ok=True)

        if scene_image_map is not None:
            file_names = scene_image_map[scene]
        else:
            file_names = sorted(f for f in os.listdir(scene_dir) if f.endswith('.jpg'))

        total_frames = len(file_names)
        if total_frames == 0:
            continue

        sampled_indices = np.linspace(0, total_frames - 1, num=num_frames_to_sample, dtype=int)
        sampled_file_list = [os.path.join(scene_dir, file_names[i]) for i in sampled_indices]

        images = load_and_preprocess_images(sampled_file_list)
        images = images.to(device, non_blocking=True).to(dtype)
        images = images.unsqueeze(0)  # (1, S, 3, H, W)

        patch_size = 14
        h_patch = images.shape[3] // patch_size
        w_patch = images.shape[4] // patch_size

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                aggregated_tokens_list, ps_idx = model.aggregator(images)

        feature = aggregated_tokens_list[-1].cpu().numpy()  # (1, S, P_total, 2C)
        ps_idx_np = ps_idx.cpu().numpy() if isinstance(ps_idx, torch.Tensor) else ps_idx

        save_path = os.path.join(scene_save_dir, 'vggt.npz')
        np.savez_compressed(save_path, feature=feature, ps_idx=ps_idx_np,
                            h_patch=h_patch, w_patch=w_patch)


if __name__ == '__main__':
    main()