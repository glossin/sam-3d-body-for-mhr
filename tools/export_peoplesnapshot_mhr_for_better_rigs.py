from __future__ import annotations

import argparse
import csv
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import h5py
import numpy as np
import torch
from tqdm import tqdm

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert raw PeopleSnapshot sequence to better_rigs MHR corrected format."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Raw PeopleSnapshot subject dir, e.g. datasets/PeopleSnapshot_raw/female-3-casual",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        type=str,
        help="better_rigs datasets/people_snapshot_corrected directory",
    )
    parser.add_argument(
        "--input_subject",
        default="",
        type=str,
        help="Input subject name. Default: basename of --input",
    )
    parser.add_argument(
        "--output_subject",
        default="",
        type=str,
        help="Output subject name. Default: same as input subject",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        type=str,
        help="SAM-3D-Body checkpoint, e.g. checkpoints/sam-3d-body-dinov3/model.ckpt",
    )
    parser.add_argument(
        "--mhr_path",
        required=True,
        type=str,
        help="SAM-3D-Body MHR asset, e.g. checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt",
    )
    parser.add_argument(
        "--stride",
        default=1,
        type=int,
        help="Use every N-th mask/video frame. For full conversion use 1.",
    )
    parser.add_argument(
        "--max_frames",
        default=0,
        type=int,
        help="Maximum number of output frames. 0 means all selected frames.",
    )
    parser.add_argument(
        "--bbox_pad",
        default=0.15,
        type=float,
        help="Padding ratio around mask bbox.",
    )
    parser.add_argument(
        "--jpeg_quality",
        default=95,
        type=int,
        help="Output JPEG quality.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing output subject directory first.",
    )
    return parser.parse_args()


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def save_pickle(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def make_corrected_camera(raw_cam: dict, height: int, width: int) -> dict:
    """
    better_rigs load_camera_corrected() expects keys:
      camera_f, camera_c, camera_k, R, t, height, width
    Raw PeopleSnapshot usually has:
      camera_f, camera_c, camera_k, camera_rt, camera_t, height, width
    """
    cam = dict(raw_cam)

    if "R" not in cam:
        rt = np.asarray(cam.get("camera_rt", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        R, _ = cv2.Rodrigues(rt)
        cam["R"] = R.astype(np.float32)

    if "t" not in cam:
        cam["t"] = np.asarray(cam.get("camera_t", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)

    cam["camera_f"] = np.asarray(cam["camera_f"], dtype=np.float32).reshape(2)
    cam["camera_c"] = np.asarray(cam.get("camera_c", [width / 2.0, height / 2.0]), dtype=np.float32).reshape(2)
    cam["camera_k"] = np.asarray(cam.get("camera_k", np.zeros(5)), dtype=np.float32).reshape(-1)

    cam["height"] = int(height)
    cam["width"] = int(width)
    return cam


def get_first_dataset(h5: h5py.File, preferred_key: str):
    if preferred_key in h5:
        return h5[preferred_key]
    dataset_keys = [k for k in h5.keys() if isinstance(h5[k], h5py.Dataset)]
    if not dataset_keys:
        raise RuntimeError(f"No dataset found in HDF5 file. Keys: {list(h5.keys())}")
    return h5[dataset_keys[0]]


def to_binary_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = np.asarray(mask)
    mask = (mask > 0).astype(np.uint8)

    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)

    return mask


def bbox_from_mask(mask: np.ndarray, pad_ratio: float) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    height, width = mask.shape[:2]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())

    box_w = max(1.0, x2 - x1 + 1.0)
    box_h = max(1.0, y2 - y1 + 1.0)
    pad = max(box_w, box_h) * pad_ratio

    x1 = max(0.0, x1 - pad)
    y1 = max(0.0, y1 - pad)
    x2 = min(float(width - 1), x2 + pad)
    y2 = min(float(height - 1), y2 + pad)

    return np.array([[x1, y1, x2, y2]], dtype=np.float32)


def scalarize(x, default_value: float) -> np.float32:
    if x is None:
        return np.float32(default_value)
    arr = np.asarray(x)
    if arr.size == 0:
        return np.float32(default_value)
    return np.float32(arr.reshape(-1)[0])


def arr32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def main():
    args = parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")

    input_dir = Path(args.input).resolve()
    input_subject = args.input_subject or input_dir.name
    output_subject = args.output_subject or input_subject
    output_root = Path(args.output_root).resolve()
    out_subject_dir = output_root / output_subject

    video_path = input_dir / f"{input_subject}.mp4"
    if not video_path.exists():
        mp4s = sorted(input_dir.glob("*.mp4"))
        if not mp4s:
            raise FileNotFoundError(f"No mp4 found in {input_dir}")
        video_path = mp4s[0]

    camera_path = input_dir / "camera.pkl"
    masks_path = input_dir / "masks.hdf5"

    if not camera_path.exists():
        raise FileNotFoundError(camera_path)
    if not masks_path.exists():
        raise FileNotFoundError(masks_path)

    if out_subject_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_subject_dir)
        else:
            raise FileExistsError(
                f"{out_subject_dir} already exists. Use --overwrite to replace it."
            )

    images_dir = out_subject_dir / "cam000" / "images"
    raw_dir = out_subject_dir / "cam000" / "mhr" / "raw"
    mhr_dir = out_subject_dir / "cam000" / "mhr"
    images_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    mhr_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_cam = load_pickle(camera_path)
    corrected_cam = make_corrected_camera(raw_cam, height=video_height, width=video_width)
    save_pickle(corrected_cam, out_subject_dir / "cam000" / "camera.pkl")

    fx, fy = np.asarray(corrected_cam["camera_f"], dtype=np.float32).reshape(2)
    focal_for_sam = float((fx + fy) * 0.5)

    cam_int_np = np.array(
        [
            [
                [focal_for_sam, 0.0, video_width / 2.0],
                [0.0, focal_for_sam, video_height / 2.0],
                [0.0, 0.0, 1.0],
            ]
        ],
        dtype=np.float32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: SAM-3D-Body estimator currently expects CUDA in this repository.")

    print("Loading SAM-3D-Body...")
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path,
        device=device,
        mhr_path=args.mhr_path,
    )

    # 不用 ViTDet、SAM2、MoGe2：
    # - bbox 直接来自 PeopleSnapshot mask
    # - mask 直接来自 PeopleSnapshot masks.hdf5
    # - camera intrinsic 直接来自 camera.pkl
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=None,
    )

    cam_int = torch.from_numpy(cam_int_np).to(device)

    metadata_path = out_subject_dir / "metadata.csv"
    shape_params_all = []
    num_written = 0
    num_failed = 0

    with h5py.File(masks_path, "r") as masks_in_h5, \
         h5py.File(out_subject_dir / "masks.hdf5", "w", libver="latest") as masks_out_h5, \
         open(metadata_path, "w", newline="") as meta_f:

        mask_ds = get_first_dataset(masks_in_h5, "masks")
        num_masks = int(mask_ds.shape[0])

        selected_mask_indices = list(range(0, num_masks, args.stride))
        if args.max_frames and args.max_frames > 0:
            selected_mask_indices = selected_mask_indices[: args.max_frames]

        mask_out_ds = masks_out_h5.create_dataset(
            "masks",
            shape=(0, video_height, video_width),
            maxshape=(None, video_height, video_width),
            dtype="uint8",
            chunks=(1, video_height, video_width),
            compression="gzip",
        )

        writer = csv.writer(meta_f)
        writer.writerow(
            [
                "output_index_1based",
                "output_image",
                "output_npz",
                "source_video_frame_index_0based",
                "source_mask_index_0based",
                "bbox_xyxy",
                "focal_length",
            ]
        )

        print(f"Input subject:  {input_subject}")
        print(f"Output subject: {output_subject}")
        print(f"Video:          {video_path}")
        print(f"Video frames:   {video_frame_count}")
        print(f"Masks:          {num_masks}")
        print(f"Selected masks: {len(selected_mask_indices)}")
        print(f"Output:         {out_subject_dir}")
        print(f"Using focal:    {focal_for_sam:.3f}")

        for mask_idx in tqdm(selected_mask_indices, desc="SAM-3D-Body MHR export"):
            # PeopleSnapshot: mask[0] 通常对应视频第 1 帧；视频第 0 帧没有 mask。
            source_frame_idx = mask_idx + 1
            if source_frame_idx >= video_frame_count:
                num_failed += 1
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                print(f"[WARN] Failed to read video frame {source_frame_idx}")
                num_failed += 1
                continue

            if frame_bgr.shape[0] != video_height or frame_bgr.shape[1] != video_width:
                frame_bgr = cv2.resize(frame_bgr, (video_width, video_height), interpolation=cv2.INTER_LINEAR)

            mask = to_binary_mask(mask_ds[mask_idx], height=video_height, width=video_width)
            bbox = bbox_from_mask(mask, args.bbox_pad)
            if bbox is None:
                print(f"[WARN] Empty mask at mask index {mask_idx}; skipping.")
                num_failed += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            try:
                outputs = estimator.process_one_image(
                    frame_rgb,
                    bboxes=bbox,
                    masks=mask,
                    cam_int=cam_int,
                    use_mask=True,
                    inference_type="full",
                )
            except Exception as e:
                print(f"[WARN] SAM-3D-Body failed at source frame {source_frame_idx}: {e}")
                num_failed += 1
                continue

            if not outputs:
                print(f"[WARN] No SAM-3D-Body output at source frame {source_frame_idx}")
                num_failed += 1
                continue

            out = outputs[0]
            num_written += 1
            frame_name = f"{num_written:06d}"

            image_path = images_dir / f"{frame_name}.jpg"
            npz_path = raw_dir / f"{frame_name}.npz"

            cv2.imwrite(
                str(image_path),
                frame_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)],
            )

            mask_out_ds.resize((num_written, video_height, video_width))
            mask_out_ds[num_written - 1] = mask.astype(np.uint8)

            # better_rigs 的 MHRCorrectedDataset 只强依赖：
            #   mhr_model_params, pred_cam_t
            # 但保存更多字段方便调试/回退估计 focal。
            shape_params = arr32(out["shape_params"]).reshape(-1)
            shape_params_all.append(shape_params)

            sam_focal = scalarize(out.get("focal_length", None), focal_for_sam)

            np.savez_compressed(
                npz_path,
                mhr_model_params=arr32(out["mhr_model_params"]).reshape(-1),
                pred_cam_t=arr32(out["pred_cam_t"]).reshape(-1),
                focal_length=np.array(focal_for_sam, dtype=np.float32),
                sam_focal_length=np.array(sam_focal, dtype=np.float32),
                pred_keypoints_2d=arr32(out.get("pred_keypoints_2d", np.empty((0, 2)))),
                pred_keypoints_3d=arr32(out.get("pred_keypoints_3d", np.empty((0, 3)))),
                pred_vertices=arr32(out.get("pred_vertices", np.empty((0, 3)))),
                pred_joint_coords=arr32(out.get("pred_joint_coords", np.empty((0, 3)))),
                pred_global_rots=arr32(out.get("pred_global_rots", np.empty((0, 3, 3)))),
                pred_pose_raw=arr32(out.get("pred_pose_raw", np.empty((0,)))),
                global_rot=arr32(out.get("global_rot", np.empty((0,)))),
                body_pose_params=arr32(out.get("body_pose_params", np.empty((0,)))),
                hand_pose_params=arr32(out.get("hand_pose_params", np.empty((0,)))),
                scale_params=arr32(out.get("scale_params", np.empty((0,)))),
                shape_params=shape_params,
                expr_params=arr32(out.get("expr_params", np.empty((0,)))),
                bbox=bbox.reshape(-1).astype(np.float32),
                source_frame_idx=np.array(source_frame_idx, dtype=np.int32),
                source_mask_idx=np.array(mask_idx, dtype=np.int32),
            )

            writer.writerow(
                [
                    num_written,
                    str(image_path.relative_to(out_subject_dir)),
                    str(npz_path.relative_to(out_subject_dir)),
                    source_frame_idx,
                    mask_idx,
                    " ".join([f"{v:.3f}" for v in bbox.reshape(-1)]),
                    f"{focal_for_sam:.6f}",
                ]
            )

    cap.release()

    if num_written == 0:
        raise RuntimeError("No frames were exported successfully.")

    # sequence-level identity coefficients: 用逐帧 shape_params 的 median，降低单帧估计噪声
    shape_np = np.median(np.stack(shape_params_all, axis=0), axis=0).astype(np.float32)
    np.save(mhr_dir / "shape.npy", shape_np)

    print("")
    print("Done.")
    print(f"Written frames: {num_written}")
    print(f"Failed frames:  {num_failed}")
    print(f"shape.npy:      {mhr_dir / 'shape.npy'}")
    print(f"metadata:       {metadata_path}")
    print("")
    print("Output tree:")
    print(f"  {out_subject_dir}/")
    print(f"    masks.hdf5")
    print(f"    cam000/camera.pkl")
    print(f"    cam000/images/*.jpg")
    print(f"    cam000/mhr/shape.npy")
    print(f"    cam000/mhr/raw/*.npz")


if __name__ == "__main__":
    main()