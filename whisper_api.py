import os
import tempfile
import whisper
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import torch

app = FastAPI(title="Whisper API", description="API for OpenAI's Whisper speech recognition model")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model on startup
model = None
#model_size = "medium"  # Default to medium for RTX 3070 8GB
model_size = "turbo"

@app.on_event("startup")
async def startup_event():
    global model
    print(f"Loading Whisper {model_size} model...")
    model = whisper.load_model(model_size)
    print("Whisper model loaded successfully!")
    
    # Print estimated VRAM usage
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Force a small operation to measure memory
        dummy = torch.ones((1,)).cuda()
        del dummy
        current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
        max_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Current GPU memory usage: {current_mem:.2f} GB")
        print(f"Peak GPU memory usage: {max_mem:.2f} GB")
        print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB")

@app.post("/transcribe/")
async def transcribe_audio(
    audio_file: UploadFile = File(...),
    language: str = Form("en"),
    task: str = Form("transcribe")
):
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix="."+audio_file.filename.split(".")[-1]) as temp_file:
            temp_file.write(await audio_file.read())
            temp_file_path = temp_file.name
        
        # Configure transcription options
        options = {}
        if language:
            options["language"] = language
        
        # Transcribe audio
        if task == "translate":
            result = model.transcribe(temp_file_path, task="translate", **options)
        else:
            result = model.transcribe(temp_file_path, **options)
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        return {
            "text": result["text"],
            "segments": result["segments"],
            "language": result["language"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory-usage/")
async def memory_usage():
    if torch.cuda.is_available():
        current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
        max_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return {
            "current_memory_usage_gb": f"{current_mem:.2f}",
            "peak_memory_usage_gb": f"{max_mem:.2f}",
            "total_gpu_memory_gb": f"{total_mem:.2f}",
            "available_memory_gb": f"{total_mem - current_mem:.2f}"
        }
    else:
        return {"error": "CUDA not available"}

if __name__ == "__main__":
    uvicorn.run("whisper_api:app", host="0.0.0.0", port=8000, reload=True)
