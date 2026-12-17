"""Графы (workflows) видеогенерации и синхронизации губ (Wan2.1 InfiniteTalk)."""

from __future__ import annotations

import math

INFINITETALK_FPS = 25
INFINITETALK_WINDOW_FRAMES = 81
INFINITETALK_MOTION_FRAMES = 9
INFINITETALK_STEP_FRAMES = INFINITETALK_WINDOW_FRAMES - INFINITETALK_MOTION_FRAMES

LIPSYNC_MODEL_LABEL = "Wan2.1 InfiniteTalk Q4"
DEFAULT_PRESET = "draft"

DEFAULT_PROMPT = (
    "a speaker talking naturally to the camera, natural head movement, "
    "blinking, expressive face, static camera"
)
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, distorted face, deformed, subtitles, watermark"

REQUIRED_MODEL_FILES = (
    ("diffusion_models", "wan2.1-i2v-14b-480p-Q4_K_M.gguf", 100 * 1024**2),
    ("diffusion_models", "Wan2_1-InfiniteTalk_Single_Q4_K_M.gguf", 100 * 1024**2),
    ("loras", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", 100 * 1024**2),
    ("text_encoders", "umt5-xxl-enc-fp8_e4m3fn.safetensors", 100 * 1024**2),
    ("clip_vision", "clip_vision_h.safetensors", 100 * 1024**2),
    ("vae", "Wan2_1_VAE_bf16.safetensors", 100 * 1024**2),
    ("wav2vec2", "wav2vec2-chinese-base_fp16.safetensors", 100 * 1024**2),
)

LIPSYNC_PRESETS = {
    "best": {
        "label": "Best Quality · 480x624 (4 шага)",
        "width": 480,
        "height": 624,
        "steps": 4,
        "cfg": 1.0,
        "audio_cfg_scale": 2.0,
        "shift": 11.0,
        "scheduler": "dpm++_sde",
        "attention_mode": "sageattn",
        "blocks_to_swap": 20,
    },
    "quality": {
        "label": "Quality · 480x624 (3 шага)",
        "width": 480,
        "height": 624,
        "steps": 3,
        "cfg": 1.0,
        "audio_cfg_scale": 2.0,
        "shift": 11.0,
        "scheduler": "dpm++_sde",
        "attention_mode": "sageattn",
        "blocks_to_swap": 20,
    },
    "draft": {
        "label": "Fast Draft · 416x544 (2 шага)",
        "width": 416,
        "height": 544,
        "steps": 2,
        "cfg": 1.0,
        "audio_cfg_scale": 1.0,
        "shift": 11.0,
        "scheduler": "dpm++_sde",
        "attention_mode": "sageattn",
        "blocks_to_swap": 20,
    },
}


def target_frame_count(duration_s: float, fps: int = INFINITETALK_FPS) -> int:
    return max(1, math.ceil(float(duration_s) * fps))


def infinitetalk_num_frames(duration_s: float, fps: int = INFINITETALK_FPS) -> int:
    """Возвращает выровненное по окнам InfiniteTalk число кадров для заданной длительности."""
    needed = target_frame_count(duration_s, fps)
    windows = (
        1
        if needed <= INFINITETALK_WINDOW_FRAMES
        else math.ceil((needed - INFINITETALK_WINDOW_FRAMES) / INFINITETALK_STEP_FRAMES) + 1
    )
    return INFINITETALK_WINDOW_FRAMES + (windows - 1) * INFINITETALK_STEP_FRAMES


def resolve_dimensions(
    preset_name: str, source_width: int | None, source_height: int | None
) -> tuple[int, int]:
    preset = LIPSYNC_PRESETS[preset_name]
    width, height = preset["width"], preset["height"]
    if source_width and source_height and source_width > source_height:
        return height, width
    return width, height


def build_lipsync_workflow(
    image_relpath: str,
    audio_relpath: str,
    filename_prefix: str,
    num_frames: int,
    seed: int = 43002,
    preset_name: str = "draft",
    positive_prompt: str = DEFAULT_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    source_width: int | None = None,
    source_height: int | None = None,
) -> dict:
    """Формирует граф узлов для генерации говорящего видео по портрету и аудиодорожке."""
    preset = LIPSYNC_PRESETS[preset_name]
    width, height = resolve_dimensions(preset_name, source_width, source_height)
    return {
        "1": {
            "class_type": "WanVideoTextEncodeCached",
            "inputs": {
                "model_name": "umt5-xxl-enc-fp8_e4m3fn.safetensors",
                "precision": "bf16",
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "quantization": "fp8_e4m3fn",
                "use_disk_cache": True,
                "device": "cpu",
            },
        },
        "2": {"class_type": "LoadImage", "inputs": {"image": image_relpath}},
        "3": {
            "class_type": "ImageResizeKJv2",
            "inputs": {
                "image": ["2", 0],
                "width": width,
                "height": height,
                "upscale_method": "lanczos",
                "keep_proportion": "pad",
                "pad_color": "0, 0, 0",
                "crop_position": "center",
                "divisible_by": 16,
                "device": "cpu",
            },
        },
        "4": {"class_type": "LoadAudio", "inputs": {"audio": audio_relpath}},
        "5": {
            "class_type": "Wav2VecModelLoader",
            "inputs": {
                "model": "wav2vec2-chinese-base_fp16.safetensors",
                "base_precision": "fp16",
                "load_device": "offload_device",
            },
        },
        "6": {
            "class_type": "MultiTalkWav2VecEmbeds",
            "inputs": {
                "wav2vec_model": ["5", 0],
                "audio_1": ["4", 0],
                "normalize_loudness": False,
                "num_frames": int(num_frames),
                "fps": float(INFINITETALK_FPS),
                "audio_scale": 1.0,
                "audio_cfg_scale": preset["audio_cfg_scale"],
                "multi_audio_type": "para",
            },
        },
        "7": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "8": {
            "class_type": "WanVideoClipVisionEncode",
            "inputs": {
                "clip_vision": ["7", 0],
                "image_1": ["3", 0],
                "strength_1": 1.0,
                "crop": "center",
                "combine_embeds": "average",
                "force_offload": True,
            },
        },
        "9": {
            "class_type": "WanVideoVAELoader",
            "inputs": {"model_name": "Wan2_1_VAE_bf16.safetensors", "precision": "bf16"},
        },
        "10": {
            "class_type": "WanVideoBlockSwap",
            "inputs": {
                "blocks_to_swap": preset["blocks_to_swap"],
                "offload_img_emb": True,
                "offload_txt_emb": True,
            },
        },
        "11": {
            "class_type": "WanVideoLoraSelect",
            "inputs": {
                "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                "strength": 1.0,
                "low_mem_load": True,
            },
        },
        "12": {
            "class_type": "MultiTalkModelLoader",
            "inputs": {"model": "Wan2_1-InfiniteTalk_Single_Q4_K_M.gguf"},
        },
        "13": {
            "class_type": "WanVideoModelLoader",
            "inputs": {
                "model": "wan2.1-i2v-14b-480p-Q4_K_M.gguf",
                "base_precision": "bf16",
                "load_device": "offload_device",
                "attention_mode": preset["attention_mode"],
                "block_swap_args": ["10", 0],
                "lora": ["11", 0],
                "multitalk_model": ["12", 0],
            },
        },
        "14": {
            "class_type": "WanVideoImageToVideoMultiTalk",
            "inputs": {
                "vae": ["9", 0],
                "width": ["3", 1],
                "height": ["3", 2],
                "frame_window_size": INFINITETALK_WINDOW_FRAMES,
                "motion_frame": INFINITETALK_MOTION_FRAMES,
                "start_image": ["3", 0],
                "clip_embeds": ["8", 0],
                "mode": "infinitetalk",
            },
        },
        "15": {
            "class_type": "WanVideoSampler",
            "inputs": {
                "model": ["13", 0],
                "image_embeds": ["14", 0],
                "steps": preset["steps"],
                "cfg": preset["cfg"],
                "shift": preset["shift"],
                "seed": int(seed),
                "scheduler": preset["scheduler"],
                "text_embeds": ["1", 0],
                "multitalk_embeds": ["6", 0],
                "denoise_strength": 1.0,
            },
        },
        "16": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["15", 0]}},
        "17": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["16", 0],
                "audio": ["4", 0],
                "frame_rate": INFINITETALK_FPS,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 19,
                "trim_to_audio": True,
                "save_output": True,
            },
        },
    }
