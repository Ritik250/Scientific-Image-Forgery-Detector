import numpy as np
import cv2
from PIL import Image
from io import BytesIO

def overlay(image,mask,alpha=.45):
    out=image.astype(np.float32).copy()
    selected=mask>0
    out[selected]=(1-alpha)*out[selected]+alpha*np.array([255,0,0])
    return out.astype(np.uint8)

def heatmap(p):
    return cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(p,0,1)*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)

def png_bytes(image):
    buf=BytesIO(); Image.fromarray(image).save(buf,format='PNG'); return buf.getvalue()
