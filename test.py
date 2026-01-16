import os
import time
import joblib
import numpy as np 
import pandas as pd


import gradio as gr

from fastapi import FastAPI,HTTPException
from fastapi.responses import JSONResponse

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

Model_Path=os.environ.get("Model_Path","iris_model.joblib")



def train_save_model(path:str =Model_Path):
    data=load_iris()
    x,y=data.data,data.target

    xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)

    model=Pipeline([("scaler",StandardScaler()),('clf',LogisticRegression(max_iter=300))])

    model.fit(xtrain,ytrain)
    acc=model.score(xtest,ytest)
    joblib.dump({"model":model,"target_names":data.target_names},path)

    print("Mode_Path",path)
    print("Acuuracy",acc)

if not os.path.exists(Model_Path):
     
    train_save_model()

bundle=joblib.load(Model_Path)
model=bundle["model"]
target_names=bundle["target_names"]






def predict_iris(sepal_length,sepal_width,petal_length,petal_width):
    t0=time.time()
    x=np.array([[sepal_length,sepal_width,petal_length,petal_width]],dtype=float)

    probs=model.predict_proba(x)[0]
    pred_id=int(np.argmax(probs))
    pred_lable=str(target_names[pred_id])

    latency_ms=round((time.time()-t0)*1000*2)

    return {

        "prediction":pred_lable,"class_id":pred_id,
        "probibilities":
        {
            str(target_names[i]):round(float(probs[i]),6) for i in range(len(probs))},
            "latency_ms":latency_ms
    }

app=FastAPI()


def gradio_predict(sl,sw,pl,pw):
    out=predict_iris(sl,sw,pl,pw)

    prob_table= [[k,v] for k,v in out['probibilities'].items()]
    meta = f"Pred:{out['prediction']} |Latency:{out["latency_ms"]} ms"
    return out["prediction"],prob_table,meta



with gr.Blocks("ML Dummy UI" ) as demo:
    gr.Markdown("Testing Model With IRIS+Gradio"
                )
    
    with gr.Row():
        sepal_length=gr.Number(value= 5.1 ,label="Sepal_Length")
        sepal_width=gr.Number(value= 3.5 ,label="sepal_width")
        petal_length=gr.Number(value= 1.4 ,label="petal_length")

        petal_width=gr.Number(value= 0.5 ,label="Spetal_width")
    btn=gr.Button("Predict")

    out_label=gr.Textbox(label="prediction")
    out_table=gr.DataFrame(headers=["class","Probability"])
    out_meta=gr.Textbox(label="Run_info")

    btn.click(fn=gradio_predict,inputs=[sepal_length,sepal_width,petal_length,petal_width],outputs=[out_label,out_table,out_meta]
              )
app=gr.mount_gradio_app(app,demo,path='/ui')

if __name__=="__main__":
    demo.launch()


