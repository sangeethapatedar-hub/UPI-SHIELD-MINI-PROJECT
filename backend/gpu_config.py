
import torch

# Automatically select GPU or CPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("================================")
print("ML COMPUTING CONFIGURATION")
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)
else:
    print("GPU unavailable. Using CPU.")

print("================================")


def move_to_device(model):
    return model.to(DEVICE)


def get_device():
    return DEVICE
