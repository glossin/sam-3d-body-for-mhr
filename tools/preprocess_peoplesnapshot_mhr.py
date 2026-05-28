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


# -------------------------------------------------------------------------
# Debug-confirmed preprocessing constants.
# These values are intentionally hard-coded instead of exposed as CLI args.
# -------------------------------------------------------------------------
FRAME_OFFSET = 0          # source_frame_idx = mask_idx + FRAME_OFFSET
ERODE_KERNEL_SIZE = 5     # reference alpha erosion kernel
BLUR_KERNEL_SIZE = 3      # reference alpha blur kernel
UNDISTORT_FRAME_AND_MASK = True


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess a raw PeopleSnapshot sequence into an MHR/RMAvatar-compatible "
            "layout. The script exports original-background images, white-background images, "
            "processed alpha masks, and SAM-3D-Body/MHR parameters."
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
        help="Use every N-th mask/video frame. Use 1 to export all selected frames.",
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
        help="Padding ratio around the bbox computed from the mask used for SAM-3D-Body.",
    )
    parser.add_argument(
        "--train_ratio",
        default=0.9,
        type=float,
        help="Train split ratio used to write config.json.",
    )
    parser.add_argument(
        "--save_original_binary_masks",
        action="store_true",
        help="Also save original 0/255 binary masks under masks_binary/ for debugging.",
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


def get_first_dataset(h5: h5py.File, preferred_key: str):
    if preferred_key in h5:
        return h5[preferred_key]
    dataset_keys = [k for k in h5.keys() if isinstance(h5[k], h5py.Dataset)]
    if not dataset_keys:
        raise RuntimeError(f"No dataset found in HDF5 file. Keys: {list(h5.keys())}")
    return h5[dataset_keys[0]]


def to_binary_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Convert a PeopleSnapshot mask to 0/1 uint8 and resize it to video resolution."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = np.asarray(mask)
    mask = (mask > 0).astype(np.uint8)

    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)

    return mask


def make_corrected_camera(raw_cam: dict, height: int, width: int) -> dict:
    """
    Normalize PeopleSnapshot camera.pkl fields.

    Raw PeopleSnapshot usually has:
      camera_f, camera_c, camera_k, camera_rt, camera_t

    This function makes sure we also have:
      R, t, height, width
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


def camera_matrix_and_distortion(corrected_cam: dict) -> tuple[np.ndarray, np.ndarray]:
    fx, fy = np.asarray(corrected_cam["camera_f"], dtype=np.float32).reshape(2)
    cx, cy = np.asarray(corrected_cam["camera_c"], dtype=np.float32).reshape(2)
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    dist_coeffs = np.asarray(corrected_cam.get("camera_k", np.zeros(5)), dtype=np.float32).reshape(-1)
    return K, dist_coeffs


def write_camera_npz_sam(path: Path, focal: float, height: int, width: int):
    """
    Write the SAM-style camera used by the existing MHR/RMAvatar preprocessing:
    centered principal point, identity extrinsic, and a single averaged focal length.
    """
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


def undistort_mask_to_binary(mask_binary: np.ndarray, K: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    """
    Undistort a 0/1 mask and convert it back to a hard binary mask.

    cv2.undistort can create interpolated values at the boundary, so thresholding
    is needed before bbox computation and SAM-3D-Body mask prompting.
    """
    undistorted = cv2.undistort(mask_binary.astype(np.uint8), K, dist_coeffs)
    return (undistorted > 0).astype(np.uint8)


def make_processed_alpha(mask_binary: np.ndarray) -> np.ndarray:
    """
    Reference-style alpha processing with hard-coded constants:

        alpha = mask * 255
        alpha = cv2.erode(alpha, RECT(5, 5))
        alpha = cv2.blur(alpha, (3, 3))

    Output is a soft alpha mask in [0, 255].
    """
    alpha = np.clip(mask_binary.astype(np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)

    erode_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (ERODE_KERNEL_SIZE, ERODE_KERNEL_SIZE),
    )
    alpha = cv2.erode(alpha, erode_kernel)
    alpha = cv2.blur(alpha, (BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE))

    return alpha.astype(np.uint8)


def composite_white_background_with_alpha(frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Composite a BGR frame over a white background using a soft alpha mask.

    alpha == 255: keep original frame
    alpha == 0:   white background
    intermediate alpha: smooth edge blending
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr must have shape [H, W, 3], got {frame_bgr.shape}")
    if alpha.shape[:2] != frame_bgr.shape[:2]:
        raise ValueError(f"alpha shape {alpha.shape[:2]} does not match frame shape {frame_bgr.shape[:2]}")

    a = alpha.astype(np.float32)[..., None] / 255.0
    frame_f = frame_bgr.astype(np.float32)
    white_f = np.full_like(frame_f, 255.0)
    out = frame_f * a + white_f * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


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
    """Save one SAM-3D-Body frame output in an MHR/RMAvatar-friendly .npz layout."""
    shape_params = ensure_1d_float(out["shape_params"], target_dim=45)
    mhr_model_params = ensure_1d_float(out["mhr_model_params"], target_dim=204)
    expr_params = ensure_1d_float(out.get("expr_params", np.empty((0,))), target_dim=72)
    pred_cam_t = ensure_1d_float(out["pred_cam_t"], target_dim=3)
    sam_focal = scalarize(out.get("focal_length", None), focal_for_sam)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mhr_model_params=mhr_model_params,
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


def find_input_files(subject_dir: Path, input_subject: str):
    video_path = subject_dir / f"{input_subject}.mp4"
    if not video_path.exists():
        mp4_candidates = sorted(subject_dir.glob("*.mp4"))
        if not mp4_candidates:
            raise FileNotFoundError(f"No .mp4 found in {subject_dir}")
        video_path = mp4_candidates[0]

    camera_path = subject_dir / "camera.pkl"
    if not camera_path.exists():
        raise FileNotFoundError(f"Expected camera.pkl at {camera_path}")

    masks_path = subject_dir / "masks.hdf5"
    if not masks_path.exists():
        raise FileNotFoundError(f"Expected masks.hdf5 at {masks_path}")

    return video_path, camera_path, masks_path


def main():
    args = parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.max_frames < 0:
        raise ValueError("--max_frames must be >= 0")
    if not (0.0 < args.train_ratio <= 1.0):
        raise ValueError("--train_ratio must be in (0, 1]")

    input_dir = Path(args.input).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    input_subject = args.input_subject.strip() or input_dir.name
    output_subject = args.output_subject.strip() or input_subject
    out_subject_dir = Path(args.output_root).expanduser().resolve() / output_subject

    if out_subject_dir.exists() and args.overwrite:
        shutil.rmtree(out_subject_dir)
    elif out_subject_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{out_subject_dir} already exists. Use --overwrite to replace it.")

    # images/: original-background frames in the same coordinate system used for inference.
    # images_white/: white-background composites generated with the processed soft alpha mask.
    images_dir = out_subject_dir / "images"
    images_white_dir = out_subject_dir / "images_white"
    masks_dir = out_subject_dir / "masks"
    raw_mhr_dir = out_subject_dir / "mhr" / "raw"
    mhr_dir = out_subject_dir / "mhr"

    images_dir.mkdir(parents=True, exist_ok=True)
    images_white_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    raw_mhr_dir.mkdir(parents=True, exist_ok=True)
    mhr_dir.mkdir(parents=True, exist_ok=True)

    binary_masks_dir = out_subject_dir / "masks_binary"
    if args.save_original_binary_masks:
        binary_masks_dir.mkdir(parents=True, exist_ok=True)

    video_path, camera_path, masks_path = find_input_files(input_dir, input_subject)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if video_frame_count <= 0:
        raise RuntimeError(f"Invalid video frame count for {video_path}")

    raw_cam = load_pickle(camera_path)
    corrected_cam = make_corrected_camera(raw_cam, height=video_height, width=video_width)
    K, dist_coeffs = camera_matrix_and_distortion(corrected_cam)

    fx, fy = np.asarray(corrected_cam["camera_f"], dtype=np.float32).reshape(2)
    focal_for_sam = float((fx + fy) * 0.5)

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
    if device.type != "cuda":
        print("WARNING: SAM-3D-Body estimator currently expects CUDA in this repository.")

    print("Loading SAM-3D-Body...")
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path,
        device=device,
        mhr_path=args.mhr_path,
    )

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
    model_params_all = []
    expr_params_all = []
    pred_cam_t_all = []
    focal_all = []
    source_frame_indices = []
    source_mask_indices = []

    num_written = 0
    num_failed = 0

    with h5py.File(masks_path, "r") as masks_in_h5, open(
        metadata_path, "w", newline="", encoding="utf-8"
    ) as meta_f:
        mask_ds = get_first_dataset(masks_in_h5, "masks")
        num_masks = int(mask_ds.shape[0])

        selected_mask_indices = list(range(0, num_masks, args.stride))
        if args.max_frames > 0:
            selected_mask_indices = selected_mask_indices[: args.max_frames]

        writer = csv.writer(meta_f)
        writer.writerow(
            [
                "output_index_0based",
                "image_path",
                "image_white_path",
                "alpha_mask_path",
                "mhr_npz_path",
                "source_video_frame_index_0based",
                "source_mask_index_0based",
                "bbox_xyxy",
                "focal_length",
                "frame_offset",
                "erode_kernel",
                "blur_kernel",
                "undistort_frame_and_mask",
            ]
        )

        print(f"Input subject:        {input_subject}")
        print(f"Output subject:       {output_subject}")
        print(f"Video:                {video_path}")
        print(f"Camera:               {camera_path}")
        print(f"Masks HDF5:           {masks_path}")
        print(f"Video resolution:     {video_width}x{video_height}, frames={video_frame_count}")
        print(f"Masks available:      {num_masks}")
        print(f"Selected masks:       {len(selected_mask_indices)}")
        print(f"Output:               {out_subject_dir}")
        print(f"Using focal:          {focal_for_sam:.3f}")
        print(f"Hard-coded offset:    {FRAME_OFFSET}")
        print(f"Hard-coded alpha ops: erode={ERODE_KERNEL_SIZE}, blur={BLUR_KERNEL_SIZE}")
        print(f"Undistort enabled:    {UNDISTORT_FRAME_AND_MASK}")

        for mask_idx in tqdm(selected_mask_indices, desc="PeopleSnapshot preprocessing"):
            source_frame_idx = mask_idx + FRAME_OFFSET
            if source_frame_idx < 0 or source_frame_idx >= video_frame_count:
                num_failed += 1
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                print(f"[WARN] Failed to read video frame {source_frame_idx}")
                num_failed += 1
                continue

            if frame_bgr.shape[0] != video_height or frame_bgr.shape[1] != video_width:
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (video_width, video_height),
                    interpolation=cv2.INTER_LINEAR,
                )

            mask_binary_raw = to_binary_mask(mask_ds[mask_idx], height=video_height, width=video_width)
            if mask_binary_raw.sum() == 0:
                print(f"[WARN] Empty mask at mask index {mask_idx}; skipping.")
                num_failed += 1
                continue

            if UNDISTORT_FRAME_AND_MASK:
                frame_for_process = cv2.undistort(frame_bgr, K, dist_coeffs)
                mask_for_process = undistort_mask_to_binary(mask_binary_raw, K, dist_coeffs)
            else:
                frame_for_process = frame_bgr
                mask_for_process = mask_binary_raw

            if mask_for_process.sum() == 0:
                print(f"[WARN] Empty mask after undistortion at mask index {mask_idx}; skipping.")
                num_failed += 1
                continue

            bbox = bbox_from_mask(mask_for_process, args.bbox_pad)
            if bbox is None:
                print(f"[WARN] Empty bbox at mask index {mask_idx}; skipping.")
                num_failed += 1
                continue

            alpha = make_processed_alpha(mask_for_process)
            white_frame_bgr = composite_white_background_with_alpha(frame_for_process, alpha)

            # SAM-3D-Body inference uses the same undistorted frame/mask that the output image/mask use.
            frame_rgb = cv2.cvtColor(frame_for_process, cv2.COLOR_BGR2RGB)

            try:
                outputs = estimator.process_one_image(
                    frame_rgb,
                    bboxes=bbox,
                    masks=mask_for_process,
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
            out_idx = num_written

            image_path = images_dir / f"image_{out_idx:04d}.png"
            image_white_path = images_white_dir / f"image_{out_idx:04d}.png"
            mask_path = masks_dir / f"mask_{out_idx:04d}.png"
            npz_path = raw_mhr_dir / f"{out_idx:06d}.npz"

            # Save both versions:
            # - images/: original-background frame, after optional undistortion.
            # - images_white/: white-background composite with processed soft alpha.
            cv2.imwrite(str(image_path), frame_for_process)
            cv2.imwrite(str(image_white_path), white_frame_bgr)
            cv2.imwrite(str(mask_path), alpha)

            if args.save_original_binary_masks:
                binary_mask_path = binary_masks_dir / f"mask_{out_idx:04d}.png"
                cv2.imwrite(str(binary_mask_path), mask_binary_raw.astype(np.uint8) * 255)

            mhr_model_params, shape_params, expr_params, pred_cam_t, focal_value = save_frame_npz(
                npz_path,
                out,
                bbox,
                source_frame_idx,
                mask_idx,
                focal_for_sam,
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
                    out_idx,
                    str(image_path.relative_to(out_subject_dir)),
                    str(image_white_path.relative_to(out_subject_dir)),
                    str(mask_path.relative_to(out_subject_dir)),
                    str(npz_path.relative_to(out_subject_dir)),
                    source_frame_idx,
                    mask_idx,
                    " ".join([f"{v:.3f}" for v in bbox.reshape(-1)]),
                    f"{focal_for_sam:.6f}",
                    FRAME_OFFSET,
                    ERODE_KERNEL_SIZE,
                    BLUR_KERNEL_SIZE,
                    int(UNDISTORT_FRAME_AND_MASK),
                ]
            )

            num_written += 1

    cap.release()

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

    print()
    print("Done.")
    print(f"Written frames: {num_written}")
    print(f"Failed/skipped: {num_failed}")
    print(f"metadata:       {metadata_path}")
    print()
    print("Output tree:")
    print(f"  {out_subject_dir}/")
    print("    config.json")
    print("    cameras.npz")
    print("    metadata.csv")
    print("    images/image_XXXX.png              # original-background image")
    print("    images_white/image_XXXX.png        # white-background image with soft alpha")
    print("    masks/mask_XXXX.png                # processed alpha mask, erode 5 + blur 3")
    print("    mhr/shape.npy")
    print("    mhr/model_params.npz")
    print("    mhr/raw/XXXXXX.npz")


if __name__ == "__main__":
    main()
