import os
import logging
from pathlib import Path

import boto3
import onnxruntime as ort

from dotenv import load_dotenv
from ultralytics import YOLO

from .prediction_helper import ResnetCarDamagePredictor


load_dotenv()

logger = logging.getLogger(__name__)


# ================= AWS S3 CONFIGURATION =================

BUCKET_NAME = os.getenv(
    "S3_BUCKET_NAME",
    "damagelensai-models-2026"
)

AWS_REGION = os.getenv(
    "AWS_DEFAULT_REGION",
    "ap-south-1"
)

CACHE_DIR = Path(
    os.getenv("MODEL_CACHE_DIR", "model_cache")
)

CACHE_DIR.mkdir(parents=True, exist_ok=True)

s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)


# ================= MODEL CONFIGURATION =================

MODEL_CONFIG = {
    "resnet_onnx": {
        "filename": "car-damage-classifier.onnx",
        "s3_key": "models/car-damage-classifier.onnx"
    },

    "fusion_onnx": {
        "filename": "fusion_model.onnx",
        "s3_key": "models/fusion_model.onnx"
    },

    "yolo_onnx": {
        "filename": "damage_detector.onnx",
        "s3_key": "models/damage_detector.onnx"
    },

    "resnet_pt": {
        "filename": "car-damage-classifier.pt",
        "s3_key": "models/car-damage-classifier.pt"
    },
}


# ================= S3 MODEL DOWNLOADER =================

def get_checkpoint_path(model_key: str) -> Path:

    if model_key not in MODEL_CONFIG:
        raise ValueError(f"Unknown model key: {model_key}")

    config = MODEL_CONFIG[model_key]

    local_path = CACHE_DIR / config["filename"]

    temp_path = local_path.with_suffix(
        local_path.suffix + ".part"
    )

    try:

        # Use locally cached model if available
        if local_path.is_file() and local_path.stat().st_size > 0:

            logger.info(
                f"Using cached {model_key}: {local_path}"
            )

            return local_path

        # Download model from AWS S3
        logger.info(
            f"Fetching {model_key} from Amazon S3..."
        )

        logger.info(
            f"Bucket: {BUCKET_NAME} | "
            f"Key: {config['s3_key']}"
        )

        s3_client.download_file(
            Bucket=BUCKET_NAME,
            Key=config["s3_key"],
            Filename=str(temp_path)
        )

        # Rename only after successful download
        temp_path.replace(local_path)

        logger.info(
            f"{model_key} downloaded successfully: {local_path}"
        )

        return local_path

    except Exception as e:

        temp_path.unlink(missing_ok=True)

        logger.exception(
            f"Failed to fetch {model_key} from Amazon S3."
        )

        raise RuntimeError(
            f"Failed to load {model_key} checkpoint: {str(e)}"
        ) from e


# ================= MODEL LOADER =================

class ModelLoader:

    def __init__(self):

        logger.info(
            "Initializing AWS S3 ModelLoader..."
        )

    def get_model_path(self, model_key: str) -> Path:

        return get_checkpoint_path(model_key)


# ================= MODEL INITIALIZATION =================

def initialize_models(class_map):

    logger.info(
        "Starting model initialization pipeline..."
    )

    try:

        # 1. Download or fetch cached model paths

        resnet_onnx_path = get_checkpoint_path(
            "resnet_onnx"
        )

        fusion_onnx_path = get_checkpoint_path(
            "fusion_onnx"
        )

        yolo_onnx_path = get_checkpoint_path(
            "yolo_onnx"
        )

        resnet_pt_path = get_checkpoint_path(
            "resnet_pt"
        )


        # 2. Configure ONNX execution providers

        available_providers = ort.get_available_providers()

        providers = ["CPUExecutionProvider"]

        if "CUDAExecutionProvider" in available_providers:

            providers.insert(
                0,
                "CUDAExecutionProvider"
            )

        logger.info(
            f"ONNX execution providers: {providers}"
        )


        # 3. Initialize ResNet ONNX

        logger.info(
            "Initializing ResNet ONNX Session..."
        )

        resnet_onnx_session = ort.InferenceSession(
            str(resnet_onnx_path),
            providers=providers
        )


        # 4. Initialize Fusion ONNX

        logger.info(
            "Initializing Fusion ONNX Session..."
        )

        fusion_onnx_session = ort.InferenceSession(
            str(fusion_onnx_path),
            providers=providers
        )


        # 5. Initialize YOLO ONNX

        logger.info(
            "Initializing YOLO ONNX Model..."
        )

        yolo_onnx_model = YOLO(
            str(yolo_onnx_path),
            task="detect"
        )


        # 6. Initialize PyTorch ResNet for Grad-CAM

        logger.info(
            "Initializing PyTorch ResNet for Grad-CAM..."
        )

        resnet_gradcam_predictor = ResnetCarDamagePredictor(
            checkpoint_path=resnet_pt_path,
            class_map=class_map
        )


        logger.info(
            "All 4 models initialized successfully."
        )

        return {
            "resnet_onnx": resnet_onnx_session,
            "fusion_onnx": fusion_onnx_session,
            "yolo_onnx": yolo_onnx_model,
            "resnet_pt": resnet_gradcam_predictor,
        }

    except Exception as e:

        logger.exception(
            "Model initialization failed."
        )

        raise RuntimeError(
            f"Model initialization failed: {str(e)}"
        ) from e