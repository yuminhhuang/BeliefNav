import torch


def angle_feature_torch(headings: torch.Tensor):
    return (
        torch.stack(
            [
                torch.sin(headings),
                torch.cos(headings),
                torch.sin(torch.zeros_like(headings)),
                torch.cos(torch.zeros_like(headings)),
            ]
        )
        .float()
        .T
    )
