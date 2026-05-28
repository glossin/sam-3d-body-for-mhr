from __future__ import annotations

import argparse
import csv
import json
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
        description=(
            "Convert a raw PeopleSnapshot sequence to an MHR/RMAvatar-compatible "
            "layout. Inference uses the original frame, while saved images are "
            "composited onto a white background using the PeopleSnapshot mask."
        )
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
        help="Output root directory. The subject directory will be created under it.",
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
        default="",
        type=str,
        help="SAM-3D-Body checkpoint, e.g. checkpoints/sam-3d-body-dinov3/model.ckpt. Not needed with --debug_overlay_only.",
    )
    parser.add_argument(
        "--mhr_path",
        default="",
        type=str,
        help="SAM-3D-Body MHR asset, e.g. checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt. Not needed with --debug_overlay_only.",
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
        "--train_ratio",
        default=0.9,
        type=float,
        help="Train split ratio used to write config.json.",
    )
    parser.add_argument(
        "--frame_offset",
        default=1,
        type=int,
        help="Temporal offset used to pair masks with video frames: source_frame_idx = mask_idx + frame_offset. PeopleSnapshot is often 1.",
    )
    parser.add_argument(
        "--debug_overlay",
        action="store_true",
        help="Save mask-on-frame overlay images under debug_overlay/ while running the normal conversion.",
    )
    parser.add_argument(
        "--debug_overlay_only",
        action="store_true",
        help="Only save overlay debug images and skip SAM-3D-Body inference/MHR export.",
    )
    parser.add_argument(
        "--debug_overlay_every",
        default=100,
        type=int,
        help="Save one debug overlay every N selected masks. Use 1 to save every selected mask.",
    )
    parser.add_argument(
        "--debug_overlay_max",
        default=50,
        type=int,
        help="Maximum number of selected masks for which overlay images are saved. Use 0 for no limit.",
    )
    parser.add_argument(
        "--debug_temporal_offsets",
        default="",
        type=str,
        help="Optional comma-separated deltas for temporal alignment checks, e.g. --debug_temporal_offsets=-2,-1,0,1,2. Each candidate uses frame_idx = mask_idx + frame_offset + delta.",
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


def normalize_camera(raw_cam: dict, height: int, width: int) -> dict:
    """
    Normalize PeopleSnapshot camera fields and make sure we have:
      camera_f, camera_c, camera_k, R, t, height, width

    R/t are kept for completeness, but this script writes a SAM-style cameras.npz
    with identity extrinsic, matching the original script's SAM camera branch.
    """
    cam = dict(raw_cam)

    if "R" not in cam:
        rt = np.asarray(cam.get("camera_rt", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        R, _ = cv2.Rodrigues(rt)
        cam["R"] = R.astype(np.float32)

    if "t" not in cam:
        cam["t"] = np.asarray(cam.get("camera_t", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)

    cam["camera_f"] = np.asarray(cam["camera_f"], dtype=np.float32).reshape(2)
    cam["camera_c"] = np.asarray(
        cam.get("camera_c", [width / 2.0, height / 2.0]), dtype=np.float32
    ).reshape(2)
    cam["camera_k"] = np.asarray(cam.get("camera_k", np.zeros(5)), dtype=np.float32).reshape(-1)

    cam["height"] = int(height)
    cam["width"] = int(width)
    return cam


def write_camera_npz_sam(path: Path, focal: float, height: int, width: int):
    """Write a SAM-style cameras.npz used by the MHR/RMAvatar layout."""
    intrinsic = np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    extrinsic = np.eye(4, dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        height=np.array(height),
        width=np.array(width),
    )


def write_config_json(path: Path, num_frames: int, train_ratio: float):
    """Write config.json consumed by RMAvatar-style frame list logic."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")

    train_end = max(0, int(round(num_frames * train_ratio)) - 1)
    train_end = min(train_end, num_frames - 1)
    test_start = min(train_end + 1, num_frames - 1)

    cfg = {
        "gender": "neutral",
        "train": {"start": 0, "end": train_end, "skip": 1},
        "test": {"start": test_start, "end": num_frames - 1, "skip": 1},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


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


def apply_white_background(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Scheme 1: only change the saved image background.

    Foreground/person pixels, where mask == 1, keep the original frame.
    Background pixels, where mask == 0, are replaced by white.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr must have shape [H, W, 3], got {frame_bgr.shape}")
    if mask.shape[:2] != frame_bgr.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match frame shape {frame_bgr.shape[:2]}")

    mask_bool = mask.astype(bool)
    white_bgr = np.full_like(frame_bgr, 255)
    white_bgr[mask_bool] = frame_bgr[mask_bool]
    return white_bgr



def parse_debug_offsets(offset_text: str) -> list[int]:
    """Parse comma-separated temporal debug offsets, e.g. "-2,-1,0,1,2"."""
    if offset_text is None or offset_text.strip() == "":
        return []
    offsets: list[int] = []
    for item in offset_text.split(","):
        item = item.strip()
        if item:
            offsets.append(int(item))
    return offsets


def make_mask_overlay(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    bbox: np.ndarray | None = None,
    label: str = "",
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Visualize mask/video alignment.

    - Red transparent area: current foreground mask.
    - Yellow contour: mask boundary.
    - Blue rectangle: bbox computed from the mask.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr must have shape [H, W, 3], got {frame_bgr.shape}")

    mask_u8 = (mask > 0).astype(np.uint8)
    if mask_u8.shape[:2] != frame_bgr.shape[:2]:
        mask_u8 = cv2.resize(
            mask_u8,
            (frame_bgr.shape[1], frame_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_u8 = (mask_u8 > 0).astype(np.uint8)

    overlay = frame_bgr.copy()

    # Fill the foreground mask with transparent red.
    color_layer = np.zeros_like(frame_bgr)
    color_layer[..., 2] = 255  # red in BGR
    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, color_layer, alpha, 0.0)
    overlay[mask_u8 > 0] = blended[mask_u8 > 0]

    # Draw mask contour in yellow.
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

    # Draw bbox in blue.
    if bbox is not None:
        x1, y1, x2, y2 = bbox.reshape(-1)[:4]
        cv2.rectangle(
            overlay,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (255, 0, 0),
            2,
        )

    if label:
        cv2.putText(
            overlay,
            label,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return overlay


def save_overlay_debug_images(
    cap: cv2.VideoCapture,
    mask: np.ndarray,
    bbox: np.ndarray | None,
    mask_idx: int,
    source_frame_idx: int,
    frame_bgr: np.ndarray,
    video_frame_count: int,
    debug_overlay_dir: Path,
    temporal_offsets: list[int],
    frame_offset: int,
) -> int:
    """
    Save overlay images for the current mask/frame pair, plus optional temporal candidates.
    Returns the number of images written.
    """
    debug_overlay_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    label = f"mask={mask_idx}, frame={source_frame_idx}, offset={frame_offset:+d}"
    overlay = make_mask_overlay(frame_bgr, mask, bbox=bbox, label=label)
    cv2.imwrite(
        str(debug_overlay_dir / f"mask_{mask_idx:06d}_frame_{source_frame_idx:06d}_overlay.jpg"),
        overlay,
    )
    written += 1

    if temporal_offsets:
        temporal_dir = debug_overlay_dir / "temporal_offsets"
        temporal_dir.mkdir(parents=True, exist_ok=True)

        for delta in temporal_offsets:
            candidate_frame_idx = mask_idx + frame_offset + delta
            if candidate_frame_idx < 0 or candidate_frame_idx >= video_frame_count:
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, candidate_frame_idx)
            ok, candidate_bgr = cap.read()
            if not ok or candidate_bgr is None:
                continue

            if candidate_bgr.shape[:2] != mask.shape[:2]:
                candidate_bgr = cv2.resize(
                    candidate_bgr,
                    (mask.shape[1], mask.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )

            cand_label = (
                f"mask={mask_idx}, frame={candidate_frame_idx}, "
                f"base_offset={frame_offset:+d}, delta={delta:+d}"
            )
            cand_overlay = make_mask_overlay(candidate_bgr, mask, bbox=bbox, label=cand_label)
            cv2.imwrite(
                str(
                    temporal_dir
                    / f"mask_{mask_idx:06d}_frame_{candidate_frame_idx:06d}_delta_{delta:+d}.jpg"
                ),
                cand_overlay,
            )
            written += 1

    return written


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


def ensure_1d_float(x, target_dim: int | None = None, fill_value: float = 0.0) -> np.ndarray:
    arr = arr32(x).reshape(-1)
    if target_dim is not None:
        if arr.size == 0:
            arr = np.full((target_dim,), fill_value, dtype=np.float32)
        elif arr.size != target_dim:
            raise ValueError(f"Expected dim {target_dim}, got {arr.size}")
    return arr.astype(np.float32)


def save_frame_npz(
    path: Path,
    out: dict,
    bbox: np.ndarray,
    source_frame_idx: int,
    source_mask_idx: int,
    focal_for_sam: float,
):
    """Save one SAM-3D-Body frame output under mhr/raw."""
    shape_params = ensure_1d_float(out["shape_params"], target_dim=45)
    mhr_model_params = ensure_1d_float(out["mhr_model_params"], target_dim=204)
    expr_params = ensure_1d_float(out.get("expr_params", np.empty((0,))), target_dim=72)
    pred_cam_t = ensure_1d_float(out["pred_cam_t"], target_dim=3)
    sam_focal = scalarize(out.get("focal_length", None), focal_for_sam)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mhr_model_params=mhr_model_params,  # [204], MHR pose/model parameters
        model_parameters=mhr_model_params,  # alias for RMAvatar/MHR reader
        pred_cam_t=pred_cam_t,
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
        expr_params=expr_params,
        expression_coeffs=expr_params,  # alias for RMAvatar/MHR reader
        bbox=bbox.reshape(-1).astype(np.float32),
        source_frame_idx=np.array(source_frame_idx, dtype=np.int32),
        source_mask_idx=np.array(source_mask_idx, dtype=np.int32),
    )
    return mhr_model_params, shape_params, expr_params, pred_cam_t, np.float32(focal_for_sam)


def main():
    args = parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if not (0.0 < args.train_ratio <= 1.0):
        raise ValueError("--train_ratio must be in (0, 1]")
    if args.debug_overlay_every < 1:
        raise ValueError("--debug_overlay_every must be >= 1")
    if not args.debug_overlay_only and (not args.checkpoint_path or not args.mhr_path):
        raise ValueError("--checkpoint_path and --mhr_path are required unless --debug_overlay_only is used")

    temporal_offsets = parse_debug_offsets(args.debug_temporal_offsets)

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
        if args.debug_overlay_only:
            # Overlay-only mode should not delete or overwrite an existing converted dataset.
            pass
        elif args.overwrite:
            shutil.rmtree(out_subject_dir)
        else:
            raise FileExistsError(f"{out_subject_dir} already exists. Use --overwrite to replace it.")

    debug_overlay_dir = out_subject_dir / "debug_overlay"

    if args.debug_overlay_only:
        out_subject_dir.mkdir(parents=True, exist_ok=True)
        debug_overlay_dir.mkdir(parents=True, exist_ok=True)
    else:
        images_dir = out_subject_dir / "images"
        masks_dir = out_subject_dir / "masks"
        raw_dir = out_subject_dir / "mhr" / "raw"
        mhr_dir = out_subject_dir / "mhr"
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        mhr_dir.mkdir(parents=True, exist_ok=True)
        if args.debug_overlay:
            debug_overlay_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_cam = load_pickle(camera_path)
    cam = normalize_camera(raw_cam, height=video_height, width=video_width)
    fx, fy = np.asarray(cam["camera_f"], dtype=np.float32).reshape(2)
    focal_for_sam = float((fx + fy) * 0.5)

    if not args.debug_overlay_only:
        write_camera_npz_sam(
            out_subject_dir / "cameras.npz",
            focal=focal_for_sam,
            height=video_height,
            width=video_width,
        )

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
    estimator = None
    cam_int = None

    if args.debug_overlay_only:
        print("Debug overlay only: skipping SAM-3D-Body model loading and MHR export.")
    else:
        if device.type != "cuda":
            print("WARNING: SAM-3D-Body estimator currently expects CUDA in this repository.")

        print("Loading SAM-3D-Body...")
        model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=args.mhr_path)

        estimator = SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=None,
            human_segmentor=None,
            fov_estimator=None,
        )

        cam_int = torch.from_numpy(cam_int_np).to(device)

    metadata_path = debug_overlay_dir / "metadata_overlay.csv" if args.debug_overlay_only else out_subject_dir / "metadata.csv"
    shape_params_all = []
    model_params_all = []
    expr_params_all = []
    pred_cam_t_all = []
    focal_all = []
    source_frame_indices = []
    source_mask_indices = []
    num_written = 0
    num_failed = 0
    num_overlay_masks = 0

    with h5py.File(masks_path, "r") as masks_in_h5, open(metadata_path, "w", newline="") as meta_f:
        mask_ds = get_first_dataset(masks_in_h5, "masks")
        num_masks = int(mask_ds.shape[0])

        selected_mask_indices = list(range(0, num_masks, args.stride))
        if args.max_frames and args.max_frames > 0:
            selected_mask_indices = selected_mask_indices[: args.max_frames]

        writer = csv.writer(meta_f)
        writer.writerow(
            [
                "output_index_0based",
                "image",
                "mask",
                "mhr_npz",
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
        print(f"Frame offset:   {args.frame_offset}  # source_frame_idx = mask_idx + frame_offset")
        print("Image saving:   white background, original frame kept for inference")
        if args.debug_overlay or args.debug_overlay_only:
            print(f"Debug overlay:  {debug_overlay_dir}")
            if temporal_offsets:
                print(f"Debug deltas:   {temporal_offsets}")

        for mask_idx in tqdm(selected_mask_indices, desc="SAM-3D-Body MHR export"):
            # PeopleSnapshot often has mask[0] paired with video frame 1.
            # Use --frame_offset to test/override this assumption.
            source_frame_idx = mask_idx + args.frame_offset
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

            should_save_overlay = (
                (args.debug_overlay or args.debug_overlay_only)
                and (args.debug_overlay_max <= 0 or num_overlay_masks < args.debug_overlay_max)
                and (mask_idx % args.debug_overlay_every == 0)
            )
            if should_save_overlay:
                save_overlay_debug_images(
                    cap=cap,
                    mask=mask,
                    bbox=bbox,
                    mask_idx=mask_idx,
                    source_frame_idx=source_frame_idx,
                    frame_bgr=frame_bgr,
                    video_frame_count=video_frame_count,
                    debug_overlay_dir=debug_overlay_dir,
                    temporal_offsets=temporal_offsets,
                    frame_offset=args.frame_offset,
                )
                num_overlay_masks += 1

            if args.debug_overlay_only:
                continue

            # Scheme 1: model inference still uses the original image.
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
            rm_idx = num_written

            image_path = images_dir / f"image_{rm_idx:04d}.png"
            mask_path = masks_dir / f"mask_{rm_idx:04d}.png"
            npz_path = raw_dir / f"{rm_idx:06d}.npz"

            # Save only the output image with a white background.
            # This does not affect SAM-3D-Body inference above.
            white_frame_bgr = apply_white_background(frame_bgr, mask)
            cv2.imwrite(str(image_path), white_frame_bgr)
            cv2.imwrite(str(mask_path), (mask.astype(np.uint8) * 255))

            mhr_model_params, shape_params, expr_params, pred_cam_t, focal_value = save_frame_npz(
                npz_path, out, bbox, source_frame_idx, mask_idx, focal_for_sam
            )

            shape_params_all.append(shape_params)
            model_params_all.append(mhr_model_params)
            expr_params_all.append(expr_params)
            pred_cam_t_all.append(pred_cam_t)
            focal_all.append(focal_value)
            source_frame_indices.append(source_frame_idx)
            source_mask_indices.append(mask_idx)

            writer.writerow(
                [
                    rm_idx,
                    str(image_path.relative_to(out_subject_dir)),
                    str(mask_path.relative_to(out_subject_dir)),
                    str(npz_path.relative_to(out_subject_dir)),
                    source_frame_idx,
                    mask_idx,
                    " ".join([f"{v:.3f}" for v in bbox.reshape(-1)]),
                    f"{focal_for_sam:.6f}",
                ]
            )
            num_written += 1

    cap.release()

    if args.debug_overlay_only:
        print("")
        print("Debug overlay done.")
        print(f"Overlay mask pairs saved: {num_overlay_masks}")
        print(f"Debug overlay dir:        {debug_overlay_dir}")
        return

    if num_written == 0:
        raise RuntimeError("No frames were exported successfully.")

    shape_np = np.median(np.stack(shape_params_all, axis=0), axis=0).astype(np.float32)
    model_params_np = np.stack(model_params_all, axis=0).astype(np.float32)
    expr_params_np = np.stack(expr_params_all, axis=0).astype(np.float32)
    pred_cam_t_np = np.stack(pred_cam_t_all, axis=0).astype(np.float32)
    focal_np = np.asarray(focal_all, dtype=np.float32)
    source_frame_np = np.asarray(source_frame_indices, dtype=np.int32)
    source_mask_np = np.asarray(source_mask_indices, dtype=np.int32)

    np.save(mhr_dir / "shape.npy", shape_np)
    np.savez_compressed(
        mhr_dir / "model_params.npz",
        model_parameters=model_params_np,
        mhr_model_params=model_params_np,
        identity_coeffs=shape_np,
        shape_params_per_frame=np.stack(shape_params_all, axis=0).astype(np.float32),
        expression_coeffs=expr_params_np,
        expr_params=expr_params_np,
        pred_cam_t=pred_cam_t_np,
        focal_length=focal_np,
        source_frame_idx=source_frame_np,
        source_mask_idx=source_mask_np,
    )
    write_config_json(out_subject_dir / "config.json", num_written, args.train_ratio)

    print("")
    print("Done.")
    print(f"Written frames: {num_written}")
    print(f"Failed frames:  {num_failed}")
    print(f"metadata:       {metadata_path}")
    print("")
    print("Output tree:")
    print(f"  {out_subject_dir}/")
    print("    config.json")
    print("    cameras.npz")
    print("    metadata.csv")
    print("    images/image_XXXX.png              # white-background images")
    print("    masks/mask_XXXX.png")
    print("    mhr/shape.npy")
    print("    mhr/model_params.npz")
    print("    mhr/raw/XXXXXX.npz")


if __name__ == "__main__":
    main()
