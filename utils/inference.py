from pathlib import Path
import torch
import numpy as np
from models.unet import UNet
from utils.preprocessing import preprocess_image, restore_original_size
ROOT=Path(__file__).resolve().parents[1]

def load_model(device='cpu'):
    model=UNet()
    weights=torch.load(ROOT/'weights/unet_epoch10.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True)
    return model.to(device).eval()

@torch.inference_mode()
def predict(model,image):
    device=next(model.parameters()).device
    x=preprocess_image(image).unsqueeze(0).to(device)
    p=torch.sigmoid(model(x).float())[0,0].cpu().numpy()
    return restore_original_size(p,*image.shape[:2])

def make_mask(probabilities,threshold,min_area):
    mask=probabilities>=threshold
    if mask.mean()<min_area: mask[:]=False
    return mask.astype(np.uint8)
