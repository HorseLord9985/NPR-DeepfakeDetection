import torch
from PIL import Image
from torchvision import transforms

from networks.resnet import resnet50

model = resnet50(num_classes=1)

state_dict = torch.load(
    "model_epoch_last_3090.pth",
    map_location="cpu"
)

model.load_state_dict(state_dict)
model.eval()

img = Image.open("foto.png").convert("RGB")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

x = transform(img).unsqueeze(0)

with torch.no_grad():
    score = model(x)

print(score)
print(torch.sigmoid(score))