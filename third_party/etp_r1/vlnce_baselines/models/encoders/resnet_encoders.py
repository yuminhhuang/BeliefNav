import os
import torch
import torch.nn as nn
from gym import spaces
from habitat_baselines.rl.ddppo.policy import resnet
from habitat_baselines.rl.ddppo.policy.resnet_policy import ResNetEncoder
import clip


class VlnResnetDepthEncoder(nn.Module):
    def __init__(self, observation_space, output_size, checkpoint):
        super().__init__()
        self.visual_encoder = ResNetEncoder(
            spaces.Dict({"depth": observation_space.spaces["depth"]}),
            baseplanes=32,
            ngroups=16,
            make_backbone=resnet.resnet50,
            normalize_visual_inputs=False,
        )
        self.visual_encoder.requires_grad_(False)
        ddppo_weights = torch.load(checkpoint, weights_only=False)
        weights_dict = {}
        for k, v in ddppo_weights["state_dict"].items():
            split_layer_name = k.split(".")[2:]
            if split_layer_name[0] != "visual_encoder":
                continue
            weights_dict[".".join(split_layer_name[1:])] = v
        self.visual_encoder.load_state_dict(weights_dict, strict=True)
        self.output_shape = (output_size,)

    def forward(self, observations):
        return self.visual_encoder(observations)


class CLIPEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        clip_checkpoint = os.environ.get("ETPR1_CLIP_CHECKPOINT", "data/clip/ViT-B-32.pt")
        if not os.path.isfile(clip_checkpoint):
            raise FileNotFoundError(
                f"Missing OpenAI CLIP checkpoint: {clip_checkpoint}. Run scripts/download_data.py first."
            )
        (self.model, _) = clip.load(clip_checkpoint, device=device)
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.eval()
        from torchvision import transforms

        self.rgb_transform = torch.nn.Sequential(
            transforms.ConvertImageDtype(torch.float),
            transforms.Normalize(
                [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
            ),
        )

    def forward(self, observations):
        rgb_observations = observations["rgb"].permute(0, 3, 1, 2)
        rgb_observations = self.rgb_transform(rgb_observations)
        output = self.model.encode_image(rgb_observations.contiguous())
        return output.float()
