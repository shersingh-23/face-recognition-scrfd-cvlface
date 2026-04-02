"""CVLFace ONNX inference wrapper with lighting normalization - matches cvlface.py API"""

import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from skimage import transform as trans

from .models.exceptions import ModelInitializationError
from .models.providers import ProviderManager

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError(
        "onnxruntime required: pip install onnxruntime or onnxruntime-gpu"
    )


def normalize_lighting_rgb(aligned_bgr: np.ndarray) -> np.ndarray:
    metrics = calculate_lighting_quality(aligned_bgr)
    severity = lighting_severity(metrics)

    # Preserve well-lit faces
    if severity < 0.15:
        return aligned_bgr

    ycrcb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_f = y.astype(np.float32) / 255.0

    mean, std = metrics["mean_brightness"], metrics["std_contrast"]

    # --- Severity-scaled gamma ---
    target_mean = 0.55
    raw_gamma = np.log(target_mean + 1e-6) / np.log(mean + 1e-6)
    gamma = 1.0 + severity * np.clip(raw_gamma - 1.0, -0.5, 0.5)
    gamma = np.clip(gamma, 0.7, 1.4)

    if abs(gamma - 1.0) > 0.05:
        y_f = np.power(y_f, gamma)

    # --- Gentle contrast only if needed ---
    if std < 0.22:
        gain = 1.0 + severity * np.clip(0.25 / (std + 1e-6) - 1.0, 0.0, 0.4)
        y_f = (y_f - y_f.mean()) * gain + y_f.mean()
        y_f = np.clip(y_f, 0.0, 1.0)

    # --- CLAHE only for strong issues ---
    if severity > 0.4:
        y_u8 = (y_f * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=1.5 + 2.5 * severity,
            tileGridSize=(8, 8),
        )
        y_f = clahe.apply(y_u8).astype(np.float32) / 255.0

    y_out = (y_f * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([y_out, cr, cb]), cv2.COLOR_YCrCb2BGR)


def normalize_lighting_rgb_adaptive(
    aligned_bgr: np.ndarray, camera_stats: Optional[dict] = None
) -> np.ndarray:
    metrics = calculate_lighting_quality(aligned_bgr)
    severity = lighting_severity(metrics)

    # Hard preserve good images
    if severity < 0.15:
        return aligned_bgr

    if camera_stats is None:
        return normalize_lighting_rgb(aligned_bgr)

    ycrcb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_f = y.astype(np.float32) / 255.0

    cam_mean = camera_stats.get("mean_luminance", 0.55)
    cam_std = camera_stats.get("std_luminance", 0.25)

    cur_mean, cur_std = metrics["mean_brightness"], metrics["std_contrast"]

    # --- Camera-relative gamma (scaled) ---
    raw_gamma = cam_mean / (cur_mean + 1e-6)
    gamma = 1.0 + severity * np.clip(raw_gamma - 1.0, -0.4, 0.4)
    gamma = np.clip(gamma, 0.7, 1.4)

    if abs(gamma - 1.0) > 0.05:
        y_f = np.power(y_f, gamma)

    # --- Contrast alignment (very gentle) ---
    std_ratio = cam_std / (cur_std + 1e-6)
    std_ratio = 1.0 + severity * np.clip(std_ratio - 1.0, -0.3, 0.3)

    y_f = (y_f - y_f.mean()) * std_ratio + y_f.mean()
    y_f = np.clip(y_f, 0.0, 1.0)

    # --- CLAHE only for strong deviation ---
    if severity > 0.45:
        y_u8 = (y_f * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=1.5 + 3.0 * severity,
            tileGridSize=(8, 8),
        )
        y_f = clahe.apply(y_u8).astype(np.float32) / 255.0

    y_out = (y_f * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([y_out, cr, cb]), cv2.COLOR_YCrCb2BGR)


def dog_rgb(img: np.ndarray) -> np.ndarray:
    """
    RGB Difference of Gaussians for extreme lighting conditions.

    Preserves color structure by operating on each channel independently.
    Use only for harsh lighting (strong side light, outdoor, extreme shadows).

    Thread-safe: operates only on input parameters.

    Args:
        img: Input image in BGR format

    Returns:
        DoG-processed image in BGR format
    """
    out = np.zeros_like(img)

    for c in range(3):
        # Two Gaussian blurs with different sigmas
        g1 = cv2.GaussianBlur(img[..., c], (3, 3), 0)
        g2 = cv2.GaussianBlur(img[..., c], (9, 9), 0)

        # Difference of Gaussians
        dog = g1.astype(np.float32) - g2.astype(np.float32)

        # Normalize to [0, 255]
        out[..., c] = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)

    return out.astype(np.uint8)


def lighting_severity(metrics: dict) -> float:
    """
    Returns severity in [0, 1]
    0   → well-lit (no correction)
    1   → extreme lighting
    """
    severity = 0.0

    severity += max(0.0, 0.35 - metrics["mean_brightness"]) * 2.0
    severity += max(0.0, metrics["mean_brightness"] - 0.75) * 2.0
    severity += max(0.0, metrics["shadow_ratio"] - 0.25)
    severity += max(0.0, 0.18 - metrics["std_contrast"])
    severity += max(0.0, 0.002 - metrics["sharpness"]) * 50.0

    return float(np.clip(severity, 0.0, 1.0))


def calculate_lighting_quality(aligned_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32) / 255.0

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, 3)

    metrics = {
        "mean_brightness": float(g.mean()),
        "std_contrast": float(g.std()),
        "shadow_ratio": float((g < 0.2).mean()),
        "highlight_ratio": float((g > 0.85).mean()),
        "dynamic_range": float(g.max() - g.min()),
        "gradient_energy": float(np.sqrt(gx**2 + gy**2).mean()),
        "sharpness": float(cv2.Laplacian(g, cv2.CV_32F).var()),
    }

    # Condition logic (robust ordering)
    if metrics["sharpness"] < 0.001:
        condition = "blurred"
    elif metrics["mean_brightness"] < 0.3:
        condition = "too_dark"
    elif metrics["mean_brightness"] > 0.75:
        condition = "too_bright"
    elif metrics["shadow_ratio"] > 0.35:
        condition = "heavy_shadows"
    elif metrics["std_contrast"] < 0.15:
        condition = "low_contrast"
    else:
        condition = "good"

    metrics["condition"] = condition
    return metrics


class CVLFaceONNX:
    """
    CVLFace ONNX wrapper with lighting normalization

    CRITICAL: This model requires:
    1. Aligned face images (112x112)
    2. Keypoints in normalized [0, 1] space
    3. Manual L2 normalization of embeddings
    4. RGB input with proper lighting normalization

    Lighting Normalization:
    - Applied AFTER alignment, BEFORE preprocessing
    - Operates on luminance only (preserves RGB structure)
    - CVLFace-safe (maintains training-time color distribution)

    Thread Safety:
    - Inference methods are thread-safe
    - Multiple threads can call get_embedding concurrently
    - ONNX Runtime InferenceSession is thread-safe for inference
    """

    # Class-level instance tracking
    _active_instances = []

    def __init__(
        self,
        model_path: str,
        use_gpu: bool = True,
        gpu_memory_limit_gb: float = 2.0,
        enable_lighting_norm: bool = True,
        enable_extreme_lighting: bool = False,
        quality_threshold: float = 12.0,
        camera_stats: Optional[Dict[str, float]] = None,
        **kwargs,
    ):
        """
        Initialize CVLFace ONNX model with lighting normalization

        Args:
            model_path: Path to .onnx model file
            use_gpu: Use GPU if available
            gpu_memory_limit_gb: GPU memory limit in GB (default: 2.0)
            enable_lighting_norm: Enable luminance-based lighting normalization (default: True)
            enable_extreme_lighting: Enable RGB DoG for extreme conditions (default: False)
            quality_threshold: Minimum embedding norm for acceptance (default: 12.0)
        """
        self.model_path = model_path
        self._is_shutdown = False

        # Lighting normalization settings
        self.enable_lighting_norm = enable_lighting_norm
        self.enable_extreme_lighting = enable_extreme_lighting
        self.quality_threshold = quality_threshold
        self.enable_lighting_norm = enable_lighting_norm
        self.camera_stats = camera_stats

        # Statistics tracking
        self.stats = {
            "total_inferences": 0,
            "rejected_low_quality": 0,
            "lighting_conditions": {
                "good": 0,
                "too_dark": 0,
                "too_bright": 0,
                "low_contrast": 0,
                "heavy_shadows": 0,
            },
        }

        # Validate model exists
        if not os.path.exists(model_path):
            from .models.exceptions import ModelInitializationError

            raise ModelInitializationError(f"ONNX model not found: {model_path}")

        # InsightFace standard landmarks for 112x112 alignment
        self.reference_landmarks = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )

        # Model config
        self.input_size = (112, 112)
        self.embedding_size = 512

        # Setup ONNX Runtime
        self._setup_onnx_session(use_gpu, gpu_memory_limit_gb)

        # Track instance
        CVLFaceONNX._active_instances.append(self)

        logger.info(
            f"CVLFace ONNX initialized: {os.path.basename(model_path)}, "
            f"lighting_norm={enable_lighting_norm}, extreme_lighting={enable_extreme_lighting}, "
            f"quality_threshold={quality_threshold}"
        )

    def _setup_onnx_session(self, use_gpu: bool, gpu_memory_limit_gb: float = 2.0):
        """Setup ONNX Runtime session with proper memory management"""
        try:
            from .models.providers import ProviderManager

            # Session options
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            sess_options.inter_op_num_threads = 2
            sess_options.intra_op_num_threads = 4
            sess_options.log_severity_level = 3  # Only errors

            # Enable memory pattern and reuse
            sess_options.enable_mem_pattern = True
            sess_options.enable_mem_reuse = True

            # Use ProviderManager for proper memory limits
            if use_gpu:
                providers = ProviderManager.create_optimized_providers(
                    gpu_memory_limit_gb=gpu_memory_limit_gb, enable_memory_limit=True
                )
                logger.info(
                    f"Using managed providers for CVLFace ONNX: {providers[0][0] if isinstance(providers[0], tuple) else providers[0]}"
                )
            else:
                providers = ["CPUExecutionProvider"]
                logger.info("Using CPU for CVLFace ONNX inference")

            # Create session
            self.session = ort.InferenceSession(
                self.model_path, sess_options=sess_options, providers=providers
            )

            # Get I/O info
            self.input_names = [inp.name for inp in self.session.get_inputs()]
            self.output_names = [out.name for out in self.session.get_outputs()]

            logger.info(f"  Session providers: {self.session.get_providers()}")
            logger.info(f"  Input names: {self.input_names}")
            logger.info(f"  Output names: {self.output_names}")

        except Exception as e:
            from .models.exceptions import ModelInitializationError

            raise ModelInitializationError(f"Failed to initialize ONNX session: {e}")

    def align_face(
        self, img: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align face using similarity transform (5-point alignment)

        Args:
            img: Input BGR image
            landmarks: (5, 2) facial landmarks in pixel coordinates

        Returns:
            Tuple of (aligned_face_112x112, normalized_landmarks_0to1)
        """
        tform = trans.SimilarityTransform()
        tform.estimate(landmarks, self.reference_landmarks)

        aligned_face = cv2.warpAffine(
            img,
            tform.params[:2],
            self.input_size,
            flags=cv2.INTER_LINEAR,
            borderValue=0,
        )

        # Transform landmarks to aligned space and normalize to [0, 1]
        aligned_landmarks = tform(landmarks)
        aligned_landmarks_normalized = aligned_landmarks / np.array([112, 112])

        return aligned_face, aligned_landmarks_normalized.astype(np.float32)

    def _apply_lighting_normalization(
        self, aligned_img: np.ndarray, return_metrics: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        """
        Apply CVLFace-safe lighting normalization.

        CRITICAL INSERTION POINT: This is called AFTER alignment, BEFORE preprocessing.

        Thread-safe: operates only on input parameters.

        Args:
            aligned_img: Aligned face image (112x112) in BGR format
            return_metrics: Whether to return lighting quality metrics

        Returns:
            Normalized image or (normalized_image, metrics) tuple
        """
        # Calculate metrics for monitoring (optional)
        metrics = calculate_lighting_quality(aligned_img)
        severity = lighting_severity(metrics)
        self.stats["lighting_conditions"][metrics["condition"]] += 1
        if severity < 0.15:
            return aligned_img

        # Apply normalization if enabled
        if self.enable_lighting_norm:
            # Use camera-adaptive normalization if stats available
            if self.camera_stats:
                aligned_img = normalize_lighting_rgb_adaptive(
                    aligned_img, self.camera_stats
                )
            else:
                aligned_img = normalize_lighting_rgb(aligned_img)

            # Apply extreme lighting correction if enabled
            if metrics["condition"] in {"heavy_shadows", "too_dark"} and severity > 0.7:
                aligned_img = dog_rgb(aligned_img)

        if return_metrics:
            return aligned_img, metrics
        else:
            return aligned_img

    def _preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """
        Preprocess image: BGR → RGB → Normalize

        DO NOT MODIFY: This must match CVLFace training preprocessing exactly.

        Returns: (1, 3, 112, 112) tensor
        """
        # BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalize: [0, 255] → [0, 1] → mean=0.5, std=0.5
        img_normalized = (img_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5

        # HWC → CHW
        img_transposed = np.transpose(img_normalized, (2, 0, 1))

        # Add batch dimension
        img_batch = np.expand_dims(img_transposed, axis=0)

        return img_batch.astype(np.float32)

    def get_embedding(
        self,
        img: np.ndarray,
        landmarks: np.ndarray,
        normalized: bool = True,
        return_quality: bool = False,
        return_lighting_metrics: bool = False,
        return_aligned_crop: bool = False,  # FIXED: Add this parameter
    ) -> Union[
        Optional[np.ndarray],
        Tuple[Optional[np.ndarray], float],
        Tuple[Optional[np.ndarray], float, dict],
        Tuple[
            Optional[np.ndarray], float, dict, np.ndarray
        ],  # FIXED: Add this return type
    ]:
        """
        Extract embedding with lighting normalization - thread-safe

        Args:
            img: Input image (BGR format)
            landmarks: Facial landmarks (5, 2)
            normalized: Whether to L2-normalize
            return_quality: Whether to return embedding norm
            return_lighting_metrics: Whether to return lighting quality metrics
            return_aligned_crop: Whether to return aligned+normalized face crops

        Returns:
            - embedding vector (if all flags False)
            - (embedding, quality) (if return_quality=True)
            - (embedding, quality, lighting_metrics) (if return_quality=True and return_lighting_metrics=True)
            - (embedding, quality, lighting_metrics, aligned_crop) (if all flags True)
            - None or tuple with None if extraction fails
        """
        try:
            self.stats["total_inferences"] += 1

            # Initialize aligned_crop
            aligned_crop = None

            # Step 1: Align face
            aligned_img, aligned_landmarks_norm = self.align_face(img, landmarks)

            # Step 2: Apply lighting normalization (CRITICAL INSERTION POINT)
            # if return_lighting_metrics:
            #     aligned_img, lighting_metrics = self._apply_lighting_normalization(
            #         aligned_img, return_metrics=True
            #     )
            # else:
            #     aligned_img = self._apply_lighting_normalization(
            #         aligned_img, return_metrics=False
            #     )
            #     lighting_metrics = None

            # Store aligned crop if requested
            if return_aligned_crop:
                aligned_crop = aligned_img.copy()

            # Step 3: Preprocess (DO NOT MODIFY)
            input_tensor = self._preprocess_image(aligned_img)

            # Step 4: Prepare keypoints: (1, 5, 2)
            keypoints = np.expand_dims(aligned_landmarks_norm, axis=0).astype(
                np.float32
            )

            # Step 5: ONNX inference
            ort_inputs = {
                self.input_names[0]: input_tensor,
                self.input_names[1]: keypoints,
            }
            ort_outputs = self.session.run(self.output_names, ort_inputs)
            embedding = ort_outputs[0].flatten()

            # Step 6: Validate
            if not np.isfinite(embedding).all():
                logger.warning("Embedding contains NaN/Inf")
                self.stats["rejected_low_quality"] += 1
                return self._format_result(
                    None,
                    0.0,
                    None,
                    aligned_crop,
                    return_quality,
                    return_lighting_metrics,
                    return_aligned_crop,
                )

            # Step 7: Get quality (norm) BEFORE normalization
            quality = float(np.linalg.norm(embedding))

            # Step 8: Quality-based rejection
            if quality < self.quality_threshold:
                logger.debug(
                    f"Embedding rejected: quality {quality:.2f} < threshold {self.quality_threshold}"
                )
                self.stats["rejected_low_quality"] += 1
                return self._format_result(
                    None,
                    quality,
                    None,
                    aligned_crop,
                    return_quality,
                    return_lighting_metrics,
                    return_aligned_crop,
                )

            # Step 9: Normalize if requested
            if normalized:
                if quality < 1e-8:
                    logger.warning("Zero norm embedding")
                    self.stats["rejected_low_quality"] += 1
                    return self._format_result(
                        None,
                        0.0,
                        None,
                        aligned_crop,
                        return_quality,
                        return_lighting_metrics,
                        return_aligned_crop,
                    )
                embedding = embedding / quality

            return self._format_result(
                embedding,
                quality,
                None,
                aligned_crop,
                return_quality,
                return_lighting_metrics,
                return_aligned_crop,
            )

        except Exception as e:
            logger.error(f"ONNX embedding extraction failed: {e}")
            self.stats["rejected_low_quality"] += 1
            # Make sure aligned_crop is defined in exception handler
            aligned_crop = None if "aligned_crop" not in locals() else aligned_crop
            return self._format_result(
                None,
                0.0,
                None,
                aligned_crop,
                return_quality,
                return_lighting_metrics,
                return_aligned_crop,
            )

    def _format_result(
        self,
        embedding: Optional[np.ndarray],
        quality: float,
        lighting_metrics: Optional[dict],
        aligned_crop: Optional[np.ndarray],  # NEW
        return_quality: bool,
        return_lighting_metrics: bool,
        return_aligned_crop: bool,  # NEW
    ) -> Union[Optional[np.ndarray], Tuple]:
        """Helper to format results based on return flags"""
        if return_aligned_crop:  # NEW
            return (embedding, quality, lighting_metrics, aligned_crop)
        elif return_quality and return_lighting_metrics:
            return (embedding, quality, lighting_metrics)
        elif return_quality:
            return (embedding, quality)
        elif return_lighting_metrics:
            return (embedding, lighting_metrics) if embedding is not None else None
        else:
            return embedding

    def get_embedding_batch(
        self,
        imgs: List[np.ndarray],
        landmarks_list: List[np.ndarray],
        normalized: bool = True,
        return_quality: bool = False,
        return_lighting_metrics: bool = False,
        return_aligned_crop: bool = False,  # NEW
    ) -> List[
        Union[
            Optional[np.ndarray],
            Tuple[Optional[np.ndarray], float],
            Tuple[Optional[np.ndarray], float, dict],
            Tuple[Optional[np.ndarray], float, dict, np.ndarray],  # NEW
        ]
    ]:
        """
        Batch embedding extraction with lighting normalization and quality scores

        Thread-safe: can be called from multiple threads concurrently.

        Args:
            imgs: List of input images (BGR format)
            landmarks_list: List of landmark arrays (5, 2) each
            normalized: Whether to L2-normalize
            return_quality: Whether to return quality scores
            return_lighting_metrics: Whether to return lighting metrics
            return_aligned_crop: Whether to return aligned+normalized face crops  # NEW

        Returns:
            List of embeddings or tuples (None for failures)
        """
        if not imgs or not landmarks_list:
            return []

        if len(imgs) != len(landmarks_list):
            raise ValueError(
                f"Mismatched inputs: {len(imgs)} images vs {len(landmarks_list)} landmarks"
            )

        # Preprocess all with lighting normalization
        batch_images = []
        batch_keypoints = []
        valid_indices = []
        all_lighting_metrics = [None] * len(imgs) if return_lighting_metrics else None
        all_aligned_crops = [None] * len(imgs) if return_aligned_crop else None  # NEW

        for i, (img, landmarks) in enumerate(zip(imgs, landmarks_list)):
            try:
                self.stats["total_inferences"] += 1

                # Align
                aligned_img, aligned_lms = self.align_face(img, landmarks)

                # # Apply lighting normalization
                # if return_lighting_metrics:
                #     aligned_img, metrics = self._apply_lighting_normalization(
                #         aligned_img, return_metrics=True
                #     )
                #     all_lighting_metrics[i] = metrics
                # else:
                #     aligned_img = self._apply_lighting_normalization(
                #         aligned_img, return_metrics=False
                #     )

                # # NEW: Store aligned crop before preprocessing
                # if return_aligned_crop:
                #     all_aligned_crops[i] = aligned_img.copy()

                # Preprocess
                input_tensor = self._preprocess_image(aligned_img)
                keypoints = np.expand_dims(aligned_lms, axis=0).astype(np.float32)

                batch_images.append(input_tensor)
                batch_keypoints.append(keypoints)
                valid_indices.append(i)

            except Exception as e:
                logger.debug(f"Failed to preprocess face {i}: {e}")
                self.stats["rejected_low_quality"] += 1

        if not batch_images:
            return [
                self._format_result(
                    None,
                    0.0,
                    all_lighting_metrics[i] if all_lighting_metrics else None,
                    all_aligned_crops[i] if all_aligned_crops else None,  # NEW
                    return_quality,
                    return_lighting_metrics,
                    return_aligned_crop,  # NEW
                )
                for i in range(len(imgs))
            ]

        try:
            # Stack into batches
            batch_images = np.concatenate(batch_images, axis=0)
            batch_keypoints = np.concatenate(batch_keypoints, axis=0)

            # Batch inference
            ort_inputs = {
                self.input_names[0]: batch_images,
                self.input_names[1]: batch_keypoints,
            }
            ort_outputs = self.session.run(self.output_names, ort_inputs)
            embeddings = ort_outputs[0]

            # Calculate quality scores BEFORE normalization
            qualities = np.linalg.norm(embeddings, axis=1)

            # Apply quality threshold
            quality_mask = qualities >= self.quality_threshold
            rejected_count = (~quality_mask).sum()
            if rejected_count > 0:
                logger.debug(
                    f"Rejected {rejected_count} embeddings below quality threshold"
                )
                self.stats["rejected_low_quality"] += rejected_count

            # Normalize if requested
            if normalized:
                norms = qualities.reshape(-1, 1)
                embeddings = embeddings / np.maximum(norms, 1e-8)

            # Map back to original indices
            results = [
                self._format_result(
                    None,
                    0.0,
                    all_lighting_metrics[i] if all_lighting_metrics else None,
                    all_aligned_crops[i] if all_aligned_crops else None,  # NEW
                    return_quality,
                    return_lighting_metrics,
                    return_aligned_crop,  # NEW
                )
                for i in range(len(imgs))
            ]

            for batch_idx, original_idx in enumerate(valid_indices):
                if quality_mask[batch_idx]:
                    results[original_idx] = self._format_result(
                        embeddings[batch_idx],
                        float(qualities[batch_idx]),
                        all_lighting_metrics[original_idx]
                        if all_lighting_metrics
                        else None,
                        all_aligned_crops[original_idx]  # NEW
                        if all_aligned_crops
                        else None,
                        return_quality,
                        return_lighting_metrics,
                        return_aligned_crop,  # NEW
                    )

            return results

        except Exception as e:
            logger.warning(f"Batch inference failed: {e}, falling back to serial")
            # Fallback to serial processing
            results = []
            for i, (img, landmarks) in enumerate(zip(imgs, landmarks_list)):
                result = self.get_embedding(
                    img,
                    landmarks,
                    normalized,
                    return_quality,
                    return_lighting_metrics,
                    return_aligned_crop,  # NEW
                )
                results.append(result)
            return results

    def enroll_person_quality_weighted(
        self,
        images: List[np.ndarray],
        landmarks_list: List[np.ndarray],
        min_frames: int = 5,
        quality_threshold: float = None,
    ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Create quality-weighted enrollment embedding for robust matching.

        CRITICAL STRATEGY:
        - High-quality frames dominate the weighted mean
        - Creates HIGH-QUALITY template for matching against low-quality queries
        - This asymmetry (HQ template + LQ query) performs better than both being LQ

        Args:
            images: List of enrollment images (different poses/lighting)
            landmarks_list: List of corresponding landmarks
            min_frames: Minimum number of valid frames required
            quality_threshold: Override default quality threshold

        Returns:
            Tuple of (weighted_mean_embedding, enrollment_stats)
            - None if insufficient quality frames
            - Stats include quality distribution and weighting info
        """
        if not images or not landmarks_list:
            return None, {"error": "No images provided"}

        if len(images) != len(landmarks_list):
            return None, {"error": "Images and landmarks count mismatch"}

        # Use instance threshold if not overridden
        if quality_threshold is None:
            quality_threshold = self.quality_threshold

        # Get embeddings with quality scores
        logger.info(f"Processing {len(images)} enrollment frames...")
        results = self.get_embedding_batch(
            images,
            landmarks_list,
            normalized=False,  # Get raw embeddings
            return_quality=True,
        )

        # Collect valid embeddings
        valid_embeddings = []
        valid_qualities = []

        for idx, result in enumerate(results):
            if result is None:
                logger.debug(f"Frame {idx}: extraction failed")
                continue

            if isinstance(result, tuple):
                emb, quality = result[
                    :2
                ]  # Handle (emb, quality) or (emb, quality, metrics)

                if emb is None:
                    logger.debug(f"Frame {idx}: None embedding")
                    continue

                if quality < quality_threshold:
                    logger.debug(
                        f"Frame {idx}: quality {quality:.2f} below threshold {quality_threshold}"
                    )
                    continue

                valid_embeddings.append(emb)
                valid_qualities.append(quality)
                logger.debug(f"Frame {idx}: ✓ quality {quality:.2f}")
            else:
                logger.warning(f"Frame {idx}: unexpected result format")
                continue

        # Validate we have enough frames
        if len(valid_embeddings) < min_frames:
            return None, {
                "error": f"Insufficient quality frames: {len(valid_embeddings)} < {min_frames}",
                "frames_processed": len(results),
                "frames_accepted": len(valid_embeddings),
            }

        logger.info(
            f"✓ {len(valid_embeddings)}/{len(images)} frames passed quality threshold"
        )

        # Convert to arrays
        embeddings_array = np.array(valid_embeddings, dtype=np.float32)
        qualities_array = np.array(valid_qualities, dtype=np.float32)

        # Weight by quality SQUARED (emphasize high quality)
        # This makes high-quality frames dominate the mean
        weights = qualities_array**2
        weights = weights / weights.sum()

        logger.info(
            f"Quality range: {qualities_array.min():.2f} - {qualities_array.max():.2f}"
        )
        logger.info(f"Top 3 weights: {sorted(weights, reverse=True)[:3]}")

        # Weighted mean
        mean_embedding = np.average(embeddings_array, weights=weights, axis=0)

        # Normalize
        mean_norm = np.linalg.norm(mean_embedding)
        if mean_norm < 1e-8:
            return None, {
                "error": "Mean embedding has zero norm",
                "frames_accepted": len(valid_embeddings),
            }

        normalized_mean = mean_embedding / mean_norm

        # Comprehensive statistics
        enrollment_stats = {
            "success": True,
            "num_frames_total": len(images),
            "num_frames_accepted": len(valid_embeddings),
            "acceptance_rate": len(valid_embeddings) / len(images),
            # Quality statistics
            "mean_quality": float(np.mean(qualities_array)),
            "std_quality": float(np.std(qualities_array)),
            "min_quality": float(np.min(qualities_array)),
            "max_quality": float(np.max(qualities_array)),
            "median_quality": float(np.median(qualities_array)),
            # Weighting statistics
            "weighted_quality": float(np.average(qualities_array, weights=weights)),
            "max_weight": float(np.max(weights)),
            "effective_frames": float(
                1.0 / np.sum(weights**2)
            ),  # Effective sample size
            # Final embedding
            "final_norm": float(mean_norm),
            "normalized": True,
        }

        logger.info(
            f"✅ Enrollment successful: weighted quality = {enrollment_stats['weighted_quality']:.2f}"
        )
        logger.info(
            f"   Effective frames: {enrollment_stats['effective_frames']:.1f}/{len(valid_embeddings)}"
        )

        return normalized_mean, enrollment_stats

    def get_statistics(self) -> dict:
        """
        Get inference and quality statistics.

        Returns:
            Dictionary with statistics
        """
        stats = self.stats.copy()
        if stats["total_inferences"] > 0:
            stats["rejection_rate"] = (
                stats["rejected_low_quality"] / stats["total_inferences"]
            )
        else:
            stats["rejection_rate"] = 0.0
        return stats

    def reset_statistics(self):
        """Reset statistics counters"""
        self.stats = {
            "total_inferences": 0,
            "rejected_low_quality": 0,
            "lighting_conditions": {
                "good": 0,
                "too_dark": 0,
                "too_bright": 0,
                "low_contrast": 0,
                "heavy_shadows": 0,
            },
        }

    def cleanup(self):
        """Cleanup resources"""
        if not self._is_shutdown:
            try:
                self.session = None

                # Remove from tracking
                if self in CVLFaceONNX._active_instances:
                    CVLFaceONNX._active_instances.remove(self)

                logger.debug("CVLFace ONNX cleanup completed")
            except Exception as e:
                logger.warning(f"Error during CVLFace ONNX cleanup: {e}")
            finally:
                self._is_shutdown = True

    def recreate_session(
        self, use_gpu: bool = True, gpu_memory_limit_gb: float = 2.0
    ) -> bool:
        """
        Recreate the ONNX session to reset memory arena.

        This method destroys the current session and creates a new one,
        releasing fragmented GPU memory and restoring optimal allocation.

        Thread Safety:
        - NOT thread-safe. Caller must ensure no inference is in progress.
        - Typically called via InferenceQueue pause mechanism.

        Args:
            use_gpu: Use GPU if available
            gpu_memory_limit_gb: GPU memory limit for new session

        Returns:
            True if recreation successful, False otherwise
        """
        if self._is_shutdown:
            logger.warning("Cannot recreate session - model is shutdown")
            return False

        logger.info("Recreating CVLFace ONNX session...")

        try:
            # Store old session reference
            old_session = self.session

            # Create new session
            self._setup_onnx_session(use_gpu, gpu_memory_limit_gb)

            # Clear old session
            if old_session is not None:
                del old_session

            # Force garbage collection
            import gc

            gc.collect()

            logger.info(" CVLFace session recreated")
            return True

        except Exception as e:
            logger.error(f"Failed to recreate CVLFace session: {e}", exc_info=True)
            return False

    def __del__(self):
        """Destructor to ensure cleanup"""
        try:
            if not self._is_shutdown:
                self.cleanup()
        except:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    @classmethod
    def _cleanup_all_instances(cls):
        """Cleanup all active instances"""
        for instance in list(cls._active_instances):
            try:
                instance.cleanup()
            except Exception as e:
                logger.warning(f"Error cleaning up CVLFace ONNX instance: {e}")
        cls._active_instances.clear()
