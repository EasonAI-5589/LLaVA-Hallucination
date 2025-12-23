"""
Utility functions for InstructBLIP.
Adapted from LAVIS.
"""

import os
import io
import re
import json
import hashlib
import urllib
import warnings
from urllib.parse import urlparse

import torch
from torch.hub import download_url_to_file, get_dir
from huggingface_hub import hf_hub_download


def now():
    """Get current timestamp string."""
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d%H%M")[:-1]


def is_url(url_or_filename):
    """Check if the input is a URL."""
    parsed = urlparse(str(url_or_filename))
    return parsed.scheme in ("http", "https")


def get_cache_path(rel_path):
    """Get cache path for storing downloaded files."""
    return os.path.expanduser(os.path.join("~/.cache/instructblip", rel_path))


def get_abs_path(rel_path, check_exists=True):
    """Get absolute path from relative path."""
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    abs_path = os.path.join(root_dir, rel_path)
    if check_exists and not os.path.exists(abs_path):
        raise FileNotFoundError(f"File not found: {abs_path}")
    return abs_path


def download_cached_file(url, check_hash=True, progress=True):
    """
    Download a file from url and cache it.

    Args:
        url: URL to download from. Can be a regular URL or huggingface URL.
        check_hash: Whether to check hash of downloaded file.
        progress: Whether to show progress bar.

    Returns:
        Path to the cached file.
    """
    if "huggingface.co" in url or "hf.co" in url:
        # Handle huggingface URLs
        parts = url.split("/")
        # Find repo_id and filename
        if "resolve" in parts:
            resolve_idx = parts.index("resolve")
            repo_id = "/".join(parts[parts.index("huggingface.co") + 1 : resolve_idx])
            filename = "/".join(parts[resolve_idx + 2 :])
        else:
            repo_id = "/".join(parts[-2:])
            filename = "model.safetensors"

        try:
            cached_file = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
            )
            return cached_file
        except Exception as e:
            warnings.warn(f"Failed to download from HuggingFace: {e}")

    # Regular URL download
    hub_dir = get_dir()
    model_dir = os.path.join(hub_dir, "checkpoints")

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    parts = urlparse(url)
    filename = os.path.basename(parts.path)

    if check_hash:
        # Use URL hash as filename to avoid conflicts
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        filename = f"{url_hash}_{filename}"

    cached_file = os.path.join(model_dir, filename)

    if not os.path.exists(cached_file):
        print(f"Downloading: {url} to {cached_file}")
        download_url_to_file(url, cached_file, progress=progress)

    return cached_file


def is_dist_avail_and_initialized():
    """Check if distributed training is available and initialized."""
    if not torch.distributed.is_available():
        return False
    if not torch.distributed.is_initialized():
        return False
    return True


def get_world_size():
    """Get world size for distributed training."""
    if not is_dist_avail_and_initialized():
        return 1
    return torch.distributed.get_world_size()


def get_rank():
    """Get rank for distributed training."""
    if not is_dist_avail_and_initialized():
        return 0
    return torch.distributed.get_rank()


def is_main_process():
    """Check if this is the main process."""
    return get_rank() == 0


def disabled_train(self, mode=True):
    """
    Overwrite model.train with this function to ensure train/eval mode
    does not change for frozen models.
    """
    return self


class GradScalerWithClip:
    """Gradient scaler with gradient clipping support."""

    def __init__(self, scaler, clip_grad=None):
        self.scaler = scaler
        self.clip_grad = clip_grad

    def __call__(self, loss, optimizer, model):
        self.scaler.scale(loss).backward()
        if self.clip_grad is not None:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_grad)
        self.scaler.step(optimizer)
        self.scaler.update()
