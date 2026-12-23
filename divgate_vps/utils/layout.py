import torch


def normalize(rgb, device):
    x = rgb.to(device, non_blocking=True).movedim(-1, -3).float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    x = x.contiguous(memory_format=torch.channels_last)
    if x.shape[-2:] == (352, 352) and x.stride() != (371712, 1, 1056, 3):
        raise ValueError(x.stride())
    return x
