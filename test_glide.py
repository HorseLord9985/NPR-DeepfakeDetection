import torch
from validate import validate
from options.test_options import TestOptions
from networks.resnet import resnet50

opt = TestOptions().parse(print_options=False)

opt.dataroot = "./datasets/glide_50_27"
opt.classes = ['']
opt.no_resize = 0
opt.no_crop = 0
opt.batch_size = 32

model = resnet50(num_classes=1)

state = torch.load(
    "model_epoch_last_3090.pth",
    map_location="cpu"
)

model.load_state_dict(state)
if len(opt.gpu_ids) > 0 and torch.cuda.is_available():
    torch.cuda.set_device(opt.gpu_ids[0])
else:
    opt.gpu_ids = []
model.eval()

acc, ap, r_acc, f_acc, _, _ = validate(model, opt)

print()
print("ACC =", acc)
print("AP  =", ap)
print("REAL =", r_acc)
print("FAKE =", f_acc)