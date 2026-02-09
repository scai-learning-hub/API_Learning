import io 
import time 
from typing import Dict,Any
import torch

from PIL import Image


from fastapi import FastAPI, UploadFile,File,HTTPException
from fastapi.responses import HTMLResponse,JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request


from torchvision.models import resnet50,ResNet50_Weights


TOPK_DEFAULT=5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 

weights= ResNet50_Weights.DEFAULT
model=resnet50(weights=weights).to(DEVICE)
model.eval()


preprocess=weights.transforms()
CATEGORIES=weights.meta["categories"]



app=FastAPI()
templates=Jinja2Templates(directory="templates")


@app.get("/",response_class=HTMLResponse)
def home(request:Request):
    return templates.TemplateResponse("index.html",{"request":request})



def load_image(data:bytes) -> Image.Image:
    try :
        return Image.open(io.BytesIO(data)).convert("RGB")
    except:
        raise HTTPException (status_code=500 , detail= "Invalid_Image")


@torch.inference_mode()
def predict(img:Image.Image,topk:int) -> Dict[str,Any]:
    start = time.time()

    x= preprocess(img).unsqueeze(0).to(DEVICE)
    logit=model(x)
    probs=torch.softmax(logit,dim=1).squeeze(0)
    topk=max(1,min(topk,probs.shape[0]))
    vals,idxs=torch.topk(probs,k=topk)

    preds=[{
        "class_id":int(i),
        "label":CATEGORIES[i],
        "proabability":round(float(p),6)
    } for p,i in zip (vals,idxs)]

    return {
        "device":DEVICE,
        "latency_ms":round((time.time()-start)*1000,2),
        "predictions":preds
    }

@app.post("/predict")
async def predict_api(file:UploadFile =File(...),
                      topk:int =TOPK_DEFAULT,):
    if not file.content_type.startswith('image/'):
        raise HTTPException (status_code=400, detail="Image File Requied")
    
    img_bytes= await file.read()

    img=load_image(img_bytes)

    results=predict(img,topk)

    return JSONResponse ({
        "filename": file.filename,**results,
    })
