from pathlib import Path

import torch


def load_dinov2(repo_or_dir, model, *, source="github", pretrained=True, weights=None, **kwargs):
    """Instantiate DINOv2 from source in the image and read weights from TORCH_HOME."""
    if repo_or_dir == "facebookresearch/dinov2":
        repo_or_dir = "/opt/repos/dinov2"
    elif source != "local":
        raise ValueError(f"Expected a local DINOv2 repository, got {repo_or_dir}")

    if pretrained:
        checkpoint_name = model.removesuffix("_reg") + ("_reg4" if model.endswith("_reg") else "")
        checkpoint = Path(weights) if weights else Path(torch.hub.get_dir()) / "checkpoints" / (
            f"{checkpoint_name}_pretrain.pth"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing local DINOv2 checkpoint at {checkpoint}")
    backbone = torch.hub.load(repo_or_dir, model, source="local", pretrained=False, **kwargs)
    if pretrained:
        backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return backbone
