# Local Whisper API
REST API for running OpenAI's Whisper speech recognition model locally

## Prerequisites
- Conda/Miniconda installed
- NVIDIA GPU with CUDA support
- CUDA Toolkit 11.5+ installed

## Setup Instructions (Windows)

1. **Create conda environment:**
   ```bash
   conda create -n whisper python=3.10
   conda activate whisper
   ```

2. **Install dependencies:**
   ```bash
   # Install PyTorch with CUDA support
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   
   conda install ffmpeg -c conda-forge
   
   # Install Whisper and API packages
   pip install openai-whisper
   pip install fastapi uvicorn[standard] python-multipart
   ```

3. **Run the API:**
   ```bash
   conda activate whisper
   
   python whisper_api.py
   ```
   
   Or double-click `start_whisper_api.bat`

## Usage

The API will start on `http://localhost:8000`

### Transcribe Audio
```bash
curl -X POST "http://localhost:8000/transcribe/" \
  -F "audio_file=@your_audio.mp3" \
  -F "language=en" \
  -F "task=transcribe"
```

### Check Memory Usage
```bash
curl http://localhost:8000/memory-usage/
```

### API Documentation
Visit `http://localhost:8000/docs` for interactive API documentation

## Model Sizes
Current: `turbo` (fastest, ~6GB VRAM)
- tiny: ~1GB
- base: ~1GB  
- small: ~2GB
- medium: ~5GB
- large: ~10GB
```

### 5. Run the API

```bash
conda activate whisper
python whisper_api.py