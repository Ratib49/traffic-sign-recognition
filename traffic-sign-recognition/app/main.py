"""Small web app and API.  Run:  uvicorn app.main:app --reload"""
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from src.predict import predict

MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Traffic Sign Recognition")


@app.post("/predict")
def classify(file: UploadFile = File(...)):
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        with Image.open(BytesIO(content)) as img:
            return {"predictions": predict(img)}
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "This file is not a readable image")


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Traffic Sign Recognition</title>
<style>body{font:16px system-ui;max-width:560px;margin:10vh auto;padding:0 20px;color:#222}
img{max-width:180px;max-height:180px;display:block;margin:20px 0}li{margin:6px 0}</style>
<h1>Traffic Sign Recognition</h1>
<label for="f">Choose a photo cropped closely around one sign</label><br><br>
<input id="f" type="file" accept="image/*"><img id="p" alt="" hidden><ol id="out"></ol><p id="err" role="alert"></p>
<script>document.getElementById('f').onchange=async e=>{const f=e.target.files[0];if(!f)return;
const p=document.getElementById('p'),o=document.getElementById('out'),err=document.getElementById('err');
p.src=URL.createObjectURL(f);p.hidden=false;o.replaceChildren();err.textContent='';
const b=new FormData();b.append('file',f);const r=await fetch('/predict',{method:'POST',body:b}),d=await r.json();
if(!r.ok){err.textContent=typeof d.detail==='string'?d.detail:'Something went wrong.';return}
for(const x of d.predictions){const li=document.createElement('li');
li.textContent=x.sign+' ('+(x.probability*100).toFixed(1)+'%)';o.append(li)}}</script></html>"""
