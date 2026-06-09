import torch

ckpt = torch.load("NPR.pth", map_location="cpu")

print(type(ckpt))

if isinstance(ckpt, dict):
    print(ckpt.keys())

ckpt = torch.load("model_epoch_last_3090.pth", map_location="cpu")

print(type(ckpt))

if isinstance(ckpt, dict):
    print(ckpt.keys())