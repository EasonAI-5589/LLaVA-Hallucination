"""
VTI Visual and Textual Direction Computation
From: https://github.com/shengliu66/VTI
"""

import torch
from torch import nn
from typing import List, Tuple
import numpy as np
from .vti_layers import get_layers


# ============== PCA Implementation ==============

def svd_flip(u, v):
    """Sign correction for SVD to ensure deterministic output."""
    max_abs_cols = torch.argmax(torch.abs(u), 0)
    i = torch.arange(u.shape[1]).to(u.device)
    signs = torch.sign(u[max_abs_cols, i])
    u *= signs
    v *= signs.view(-1, 1)
    return u, v


class PCA(nn.Module):
    """PCA implementation using SVD."""

    def __init__(self, n_components):
        super().__init__()
        self.n_components = n_components

    @torch.no_grad()
    def fit(self, X):
        """
        Fit PCA on data X.
        X shape: (n_samples, n_features) or (batch, n_samples, n_features)
        """
        if X.dim() == 2:
            # Standard PCA: (n_samples, n_features)
            n, d = X.size()
            if self.n_components is not None:
                d = min(self.n_components, d)
            self.register_buffer("mean_", X.mean(0, keepdim=True))
            Z = X - self.mean_
            U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
            Vt = Vh
            U, Vt = svd_flip(U, Vt)
            self.register_buffer("components_", Vt[:d])
        else:
            # Batched PCA: (batch, n_samples, n_features)
            self.register_buffer("mean_", X.mean(1, keepdim=True))
            Z = X - self.mean_
            U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
            Vt = Vh
            d = self.n_components if self.n_components else Vt.shape[-2]
            self.register_buffer("components_", Vt[:, :d])
        return self

    def transform(self, X):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(X - self.mean_, self.components_.transpose(-2, -1))

    def inverse_transform(self, Y):
        return torch.matmul(Y, self.components_) + self.mean_


# ============== Helper Functions ==============

def average_tuples(tuples: List[Tuple[torch.Tensor]]) -> Tuple[torch.Tensor]:
    """Average tensors at corresponding positions across tuples."""
    if not tuples:
        raise ValueError("The input list of tuples is empty.")

    n = len(tuples[0])
    if not all(len(t) == n for t in tuples):
        raise ValueError("All tuples must have the same length.")

    averaged_tensors = []
    for i in range(n):
        tensors_at_i = torch.stack([t[i].detach().cpu() for t in tuples])
        averaged_tensor = tensors_at_i.mean(dim=0)
        averaged_tensors.append(averaged_tensor)

    return tuple(averaged_tensors)


def mask_patches(tensor, indices, patch_size=14):
    """
    Creates a new tensor where specified patches are set to the mean.

    Args:
        tensor: Input tensor of shape (C, H, W)
        indices: Indices of the patches to modify
        patch_size: Size of one side of the square patch

    Returns:
        New tensor with modified patches
    """
    new_tensor = tensor.clone()
    mean_values = tensor.mean(dim=(1, 2), keepdim=True)
    patches_per_row = tensor.shape[2] // patch_size

    for index in indices:
        row = index // patches_per_row
        col = index % patches_per_row
        start_x = col * patch_size
        start_y = row * patch_size
        new_tensor[:, start_y:start_y + patch_size, start_x:start_x + patch_size] = \
            mean_values.expand(-1, patch_size, patch_size)

    return new_tensor


def create_corrupted_image(image_tensor, mask_ratio=0.99, patch_size=14, num_trials=50):
    """
    Create corrupted versions of an image by masking patches.

    Args:
        image_tensor: Original image tensor (C, H, W)
        mask_ratio: Ratio of patches to mask (default 0.99)
        patch_size: Size of patches (default 14 for ViT)
        num_trials: Number of corrupted versions to create

    Returns:
        List of corrupted image tensors
    """
    corrupted_list = []
    token_numbers = image_tensor.shape[-1] * image_tensor.shape[-2] / (patch_size ** 2)

    for _ in range(num_trials):
        mask_index = torch.randperm(int(token_numbers))[:int(mask_ratio * token_numbers)]
        corrupted = mask_patches(image_tensor, mask_index, patch_size=patch_size)
        corrupted_list.append(corrupted)

    return corrupted_list


# ============== Visual VTI ==============

def get_visual_hiddenstates(model, image_tensors, model_is_llava=True):
    """
    Get hidden states from Vision Encoder for a list of images.

    Args:
        model: The VLM model
        image_tensors: List of (corrupted_images, original_image) tuples
        model_is_llava: Whether the model is LLaVA

    Returns:
        List of (corrupted_states, original_states) tuples
    """
    h_all = []

    with torch.no_grad():
        if model_is_llava:
            try:
                vision_model = model.model.vision_tower.vision_tower.vision_model
            except:
                vision_model = model.vision_model
        else:
            vision_model = model.transformer.visual
            model.transformer.visual.output_hidden_states = True

        for example_id in range(len(image_tensors)):
            embeddings_for_all_styles = []

            for style_id in range(len(image_tensors[example_id])):
                if isinstance(image_tensors[example_id][style_id], list):
                    # Multiple corrupted versions -> average
                    h = []
                    for image_tensor_ in image_tensors[example_id][style_id]:
                        if model_is_llava:
                            h_ = vision_model(
                                image_tensor_.unsqueeze(0).half().cuda(),
                                output_hidden_states=True,
                                return_dict=True
                            ).hidden_states
                        else:
                            _, h_ = vision_model(image_tensor_.unsqueeze(0).cuda())
                        h.append(h_)
                    h = average_tuples(h)
                else:
                    # Single image
                    if model_is_llava:
                        h = vision_model(
                            image_tensors[example_id][style_id].unsqueeze(0).half().cuda(),
                            output_hidden_states=True,
                            return_dict=True
                        ).hidden_states
                    else:
                        _, h = vision_model(
                            image_tensors[example_id][style_id].unsqueeze(0).cuda()
                        )

                # Extract all layers, all tokens
                embedding_token = []
                for layer in range(len(h)):
                    embedding_token.append(h[layer][:, :].detach().cpu())
                embedding_token = torch.cat(embedding_token, dim=0)
                embeddings_for_all_styles.append(embedding_token)

            h_all.append(tuple(embeddings_for_all_styles))

        if not model_is_llava:
            model.transformer.visual.output_hidden_states = False

    return h_all


def obtain_visual_vti(model, image_tensors, rank=1, model_is_llava=True):
    """
    Compute Visual VTI direction.

    Args:
        model: The VLM model
        image_tensors: List of (corrupted_images_list, original_image) tuples
        rank: PCA rank (default 1)
        model_is_llava: Whether the model is LLaVA

    Returns:
        direction: Visual steering direction (n_layers, n_tokens, feat_dim)
        reading_direction: Mean difference direction
    """
    hidden_states = get_visual_hiddenstates(model, image_tensors, model_is_llava=model_is_llava)
    n_layers, n_tokens, feat_dim = hidden_states[0][0].shape
    num_demonstration = len(hidden_states)

    hidden_states_all = []
    for demonstration_id in range(num_demonstration):
        # corrupted - original (direction from original to corrupted = missing info direction)
        h = hidden_states[demonstration_id][0].reshape(n_tokens, -1) - \
            hidden_states[demonstration_id][1].reshape(n_tokens, -1)
        hidden_states_all.append(h)

    # Stack: (n_tokens, n_demos, D) where D = n_layers * feat_dim
    fit_data = torch.stack(hidden_states_all, dim=1)

    # PCA per token position
    pca = PCA(n_components=rank).to(fit_data.device).fit(fit_data.float())
    direction = (pca.components_.sum(dim=1, keepdim=True) + pca.mean_).mean(1).view(
        n_layers, n_tokens, -1
    )
    reading_direction = fit_data.mean(1).view(n_layers, n_tokens, -1)

    return direction, reading_direction


# ============== Textual VTI ==============

def get_textual_hiddenstates(model, inputs, image_tensor):
    """
    Get hidden states from LLM Decoder for text inputs.

    Args:
        model: The VLM model
        inputs: List of (neg_input, pos_input) tuples
        image_tensor: List of image tensors corresponding to each example

    Returns:
        List of (neg_states, pos_states) tuples
    """
    h_all = []

    with torch.no_grad():
        for example_id in range(len(inputs)):
            embeddings_for_all_styles = []

            for style_id in range(len(inputs[example_id])):
                if image_tensor is None:
                    h = model(
                        **inputs[example_id][style_id],
                        output_hidden_states=True,
                        return_dict=True
                    ).hidden_states
                else:
                    h = model(
                        inputs[example_id][style_id],
                        images=image_tensor[example_id][-1].unsqueeze(0).half().cuda(),
                        use_cache=False,
                        output_hidden_states=True,
                        return_dict=True
                    ).hidden_states

                # Extract last token from each layer
                embedding_token = []
                for layer in range(len(h)):
                    embedding_token.append(h[layer][:, -1].detach().cpu())
                embedding_token = torch.cat(embedding_token, dim=0).cpu().clone()
                embeddings_for_all_styles.append(embedding_token)

            h_all.append(tuple(embeddings_for_all_styles))

    return h_all


def obtain_textual_vti(model, inputs, image_tensors, rank=1):
    """
    Compute Textual VTI direction.

    Args:
        model: The VLM model
        inputs: List of (neg_input_ids, pos_input_ids) tuples (hallucination vs correct)
        image_tensors: List of image tensors
        rank: PCA rank (default 1)

    Returns:
        direction: Textual steering direction (n_layers, hidden_dim)
        reading_direction: Mean difference direction
    """
    hidden_states = get_textual_hiddenstates(model, inputs, image_tensors)
    num_demonstration = len(hidden_states)

    hidden_states_all = []
    neg_all = []
    pos_all = []

    for demonstration_id in range(num_demonstration):
        # pos - neg (direction from hallucination to correct)
        h = hidden_states[demonstration_id][1].view(-1) - \
            hidden_states[demonstration_id][0].view(-1)
        hidden_states_all.append(h)
        neg_all.append(hidden_states[demonstration_id][0].view(-1))
        pos_all.append(hidden_states[demonstration_id][1].view(-1))

    fit_data = torch.stack(hidden_states_all)

    pca = PCA(n_components=rank).to(fit_data.device).fit(fit_data.float())

    direction = (pca.components_.sum(dim=0, keepdim=True) + pca.mean_).mean(0).view(
        hidden_states[demonstration_id][0].size(0),
        hidden_states[demonstration_id][0].size(1)
    )
    reading_direction = fit_data.mean(0).view(
        hidden_states[demonstration_id][0].size(0),
        hidden_states[demonstration_id][0].size(1)
    )

    return direction, reading_direction
