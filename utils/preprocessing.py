import cv2
import numpy as np
import torch

def geometry(h,w,size=512):
    scale=min(size/w,size/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    return nh,nw,(size-nh)//2,(size-nw)//2

def preprocess_image(image,size=512):
    h,w=image.shape[:2]
    nh,nw,top,left=geometry(h,w,size)
    x=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    x=cv2.copyMakeBorder(x,top,size-nh-top,left,size-nw-left,cv2.BORDER_CONSTANT,value=(0,0,0))
    return torch.from_numpy(x.astype(np.float32)/255).permute(2,0,1)

def restore_original_size(probability_map,h,w,size=512):
    nh,nw,top,left=geometry(h,w,size)
    return cv2.resize(probability_map[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_LINEAR)
