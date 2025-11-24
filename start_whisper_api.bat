@echo off
REM Clear CUDA memory cache
python -c "import torch; torch.cuda.empty_cache()"

REM Activate conda environment and start the API server
call conda activate whisper
python whisper_api.py
pause