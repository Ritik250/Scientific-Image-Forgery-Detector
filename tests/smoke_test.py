import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from utils.inference import load_model,predict,make_mask,ROOT
from utils.visualization import overlay,heatmap,png_bytes
torch.set_num_threads(2)
m=load_model(); assert sum(p.numel() for p in m.parameters())==7763041
assert all(torch.isfinite(p).all() for p in m.parameters())
x=np.array(Image.open(ROOT/'samples/synthetic_demo.png').convert('RGB')); p=predict(m,x)
assert p.shape==x.shape[:2] and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
for t,a in [(0.9,.01),(.85,0),(.3,.0001)]:
 mask=make_mask(p,t,a); assert mask.shape==p.shape; assert overlay(x,mask).shape==x.shape; assert png_bytes(mask*255)
assert heatmap(p).shape==x.shape
print('PASS: strict weight loading, finite parameters, CPU inference, original dimensions, all modes, PNG export')
