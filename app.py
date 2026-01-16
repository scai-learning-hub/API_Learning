import torch
from PIL import Image
import os,io
import time

from typing import List,Dict,Any

import gradio as gr

from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import JSONResponse

from torchvision.models import ResNet50_Weights,resnet50


Sample_Dir=os.environ.get("Sample_Dir","Sample_Images")
TopK_Default=int(os.environ.get("TopK","5"))

Device= "cuda" if torch.cuda.is_available() else "cpu"



weights=ResNet50_Weights.DEFAULT
model=resnet50(weights=weights).to(Device)
model.eval()

preprocess=weights.transforms()
Categories=weights.meta.get("categories",None)



def list_sample_images(folder:str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    exts={".jpg",".jpeg",".png",".webp"}

    files=[]
    for f in os.listdir(folder):
        p=os.path.join(folder,f)
        if os.path.isfile(p) and os.path.splitext(f.lower())[1] in exts:
            files.append(p)
    files.sort()
    return files

def load_pil_from_bytes(b:bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(b)).convert("RGB")
    except Exception:
        raise HTTPException (status_code=400 ,detail="Invalid Image")
    
# @torch.inference_mode()
# def predict_pil(img:Image.Image,topk:int=TopK_Default) ->Dict[str,Any]:
#     t0=time.time()
#     x=preprocess(img).unsqueeze(0).to(Device)
#     logits=model(x)
#     probs=torch.softmax(logits,dim=1).unsqueeze(0)

#     topk=max(1,min(int(topk),probs.numel()))

#     val,idxs=torch.topk(probs,k=topk)
#     print("IND-----------------------------",idxs.tolist())

#     preds=[]
#     for p ,idx in zip(val.tolist(),idxs.tolist()):
#         print("Cate--------------------------------------",idx)

#         label=Categories[idx] if Categories else f"class_{idx}"

#         preds.append({"class_id":idx,"label":label,"probability":round(p,6)})

#         latency_ms=round((time.time()-t0)*1000,2)

#         return {"device":Device,"latency_ms":latency_ms,"topk":topk,"predictions":preds}

@torch.inference_mode()
def predict_pil(img: Image.Image, topk: int = TopK_Default) -> Dict[str, Any]:
    t0 = time.time()

    x = preprocess(img).unsqueeze(0).to(Device)  # [1,3,224,224]
    logits = model(x)                            # [1,1000]
    probs = torch.softmax(logits, dim=1).squeeze(0)  # [1000]

    num_classes = probs.shape[0]
    topk = max(1, min(int(topk), num_classes))

    vals, idxs = torch.topk(probs, k=topk)  # both [topk]

    preds = []
    for p, idx in zip(vals.tolist(), idxs.tolist()):
        label = Categories[idx] if Categories else f"class_{idx}"
        preds.append(
            {"class_id": int(idx), "label": label, "probability": round(float(p), 6)}
        )

    latency_ms = round((time.time() - t0) * 1000, 2)
    return {"device": Device, "latency_ms": latency_ms, "topk": topk, "predictions": preds}

    

app=FastAPI(title="Gradio_Based_API")


@app.get('/health')
def health_check():
    return {"status":"Ok","Device":Device}

@app.post("/predict")
async def predict_api(
    file: UploadFile = File(...),
    topk: int = TopK_Default
):
    # Accept ONLY image files
    if (not file.content_type) or (not file.content_type.startswith("image/")):
        raise HTTPException(
            status_code=400,
            detail="Expected an image file"
        )

    image_bytes = await file.read()
    img = load_pil_from_bytes(image_bytes)

    out = predict_pil(img, topk=topk)

    return JSONResponse(
        {
            "filename": file.filename,
            **out
        }
    )



#   Gradio UI 

sample_paths=list_sample_images(Sample_Dir)
sample_names=[os.path.basename(p) for p  in sample_paths]


def gradio_predict_from_upload(img:Image.Image,topk:int):
    if img is None:
        return None,[],"Upload_Image"
    out=predict_pil(img.convert("RGB"),topk=topk)
    table=[[[p['label'],p['probability']],p["class_id"]] for p in out["predictions"]]  

    meta = f"Device: {out['device']} | Latency: {out['latency_ms']} ms"    
    return img,table,meta




with gr.Blocks("Resnet Demo") as demo :
    gr.Markdown(f" Resnet Demo for Image Classifier")

    with gr.Tab("Upload_Image"):
        up=gr.Image(type="pil",label="Upload an Image")
        topk2=gr.Slider(1,10,value=TopK_Default,step=1,label="Top_K")
        btn2=gr.Button("Predict")
        out_image2=gr.Image(label="Upload_Image")
        out_tb2=gr.Dataframe(headers=["Label","Probabilty","Class_ID"])
        out_meta2=gr.Textbox(label="Run Info")

        btn2.click(gradio_predict_from_upload,inputs=[up,topk2],outputs=[out_image2,out_tb2,out_meta2])


app=gr.mount_gradio_app(app,demo,path="/ui")

if __name__=="__main__":
    demo.launch()

