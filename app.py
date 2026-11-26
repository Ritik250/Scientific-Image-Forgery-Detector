import hashlib
import json
from pathlib import Path
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from utils.inference import load_model,predict,make_mask
from utils.visualization import overlay,heatmap,png_bytes
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'model_config.json').read_text())
st.set_page_config(page_title='Scientific Image Forgery Detector',page_icon='🔬',layout='wide')
@st.cache_resource
def get_model(device): return load_model(device)

st.title('Scientific Image Forgery Detector')
st.caption('U-Net • Copy-move forgery screening • Research prototype')
st.warning('Experimental screening only. A flag is not proof of manipulation; an unflagged image is not proof of authenticity.')
page=st.sidebar.radio('Workspace',['Analyze image','Model performance','Methodology'])
if page=='Analyze image':
    mode = 'Sensitive'
    threshold = 0.40
    min_area = 0.0001

    st.sidebar.info('Automatic forgery detection enabled')
    device=st.sidebar.selectbox('Compute device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
    upload=st.file_uploader('Upload a scientific image',type=['png','jpg','jpeg','tif','tiff','bmp'])
    demo=st.checkbox('Use synthetic demonstration image (not validation data)',value=False)
    if upload or demo:
        try:
            raw=(ROOT/'samples/synthetic_demo.png').read_bytes() if demo else upload.getvalue()
            with Image.open(BytesIO(raw)) as im:
                if im.width*im.height>20_000_000: raise ValueError('Image exceeds 20 megapixels. Resize it first.')
                image=np.array(im.convert('RGB'))
            key=(hashlib.sha256(raw).hexdigest(),device)
            if st.session_state.get('prediction_key')!=key:
                with st.spinner('Running U-Net inference…'):
                    st.session_state['probability']=predict(get_model(device),image)
                    st.session_state['prediction_key']=key
            p=st.session_state['probability']; mask=make_mask(p,threshold,min_area)
            flagged=bool(mask.any()); area=float(mask.mean())
            st.subheader('Suspicious regions flagged' if flagged else 'No suspicious regions flagged')
            a,b,c=st.columns(3); a.metric('Flagged area',f'{area*100:.3f}%'); b.metric('Peak pixel score',f'{p.max():.3f}'); c.metric('Image dimensions',f'{image.shape[1]} × {image.shape[0]}')
            st.caption('Pixel scores are not calibrated image-level confidence. ''Detection parameters are fixed.')
            cols=st.columns(3)
            for col,arr,label in zip(cols,[image,heatmap(p),overlay(image,mask)],['Original','Probability heatmap (blue low, red high)','Flagged regions']): col.image(arr,caption=label,use_container_width=True)
            st.image(mask*255,caption='Binary mask (white = flagged)',width=320)
            report={'mode':mode,'threshold':threshold,'min_area_fraction':min_area,'flagged':flagged,'flagged_area_fraction':area,'peak_pixel_score':float(p.max()),'width':image.shape[1],'height':image.shape[0],'checkpoint_epoch':10,'warning':'Research prototype; not proof of forgery or authenticity.'}
            buf=BytesIO()
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                z.writestr('mask.png',png_bytes(mask*255)); z.writestr('overlay.png',png_bytes(overlay(image,mask))); z.writestr('heatmap.png',png_bytes(heatmap(p))); z.writestr('analysis.json',json.dumps(report,indent=2))
            a,b=st.columns(2); a.download_button('Download binary mask',png_bytes(mask*255),'mask.png','image/png'); b.download_button('Download analysis ZIP',buf.getvalue(),'analysis.zip','application/zip')
        except Exception as exc: st.error(f'Unable to analyze image: {exc}')
    else: st.info('Upload an image or select the synthetic demo to begin.')
elif page=='Model performance':
    st.header('Measured validation results')
    st.caption('1,031 validation images; same split used for tuning. Not independent test results.')
    a,b,c=st.columns(3); a.metric('Training images','4,097'); b.metric('Best tuned oF1','0.47094'); c.metric('Always-authentic baseline','0.46557')
    modes=pd.read_csv(ROOT/'results/selected_detection_modes.csv'); st.dataframe(modes.round(5),hide_index=True)
    history=pd.read_csv(ROOT/'results/training_history.csv').set_index('epoch')
    st.subheader('Training history'); st.line_chart(history[['train_loss','val_loss']]); st.line_chart(history[['of1','forged_of1','authentic_accuracy']])
    for name in ['detection_modes','threshold_optimization','optimization_heatmap']: st.image(str(ROOT/f'assets/graphs/{name}.png'))
    st.info('Strict mode flags only 10.53% of forged validation images; Sensitive mode incorrectly flags 82.08% of authentic images. Balanced accuracy is 57.79% in Balanced mode.')
    st.download_button('Download full tuning CSV',(ROOT/'results/threshold_optimization.csv').read_bytes(),'threshold_optimization.csv','text/csv')
else:
    st.header('Methodology')
    st.markdown('RGB input → aspect-preserving resize and black padding → U-Net logits → sigmoid → remove padding and resize → threshold → minimum total area filter → overlay. The network uses 7,763,041 trainable parameters and a single output mask. Training used BCE + Dice loss and AdamW for 10 epochs.')
    st.image(str(ROOT/'assets/diagrams/unet.png'))
    st.markdown('The dataset split groups images by image ID to avoid authentic/forged pair overlap. Paper-level leakage was not ruled out. Multiple ground-truth masks were merged for training. Evaluation used reconstructed object-level F1 and a single predicted mask; official leaderboard equivalence is not independently verified. Small regions can disappear during resizing. The network does not explicitly match copied patches or establish misconduct.')
    st.markdown('[Competition dataset](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/data)')
