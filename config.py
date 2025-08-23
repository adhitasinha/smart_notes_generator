import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Keys
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    
    # Model configurations
    WHISPER_MODEL = 'base'  # base, small, medium, large
    SUMMARIZATION_MODEL = 'facebook/bart-large-cnn'
    
    # Audio processing
    SAMPLE_RATE = 16000
    MAX_AUDIO_LENGTH = 30 * 60  # 30 minutes in seconds
    
    # Text processing
    MAX_CHUNK_SIZE = 1024
    SUMMARY_MAX_LENGTH = 150
    SUMMARY_MIN_LENGTH = 30
    
    # File paths
    INPUT_DIR = 'data/input'
    TEMP_DIR = 'data/temp'
    OUTPUT_DIR = 'data/output'
    
    # OCR settings
    TESSERACT_CONFIG = '--oem 3 --psm 6'
    
    # Export settings
    PDF_FONT_SIZE = 12
    PDF_LINE_HEIGHT = 1.5

# Create directories if they don't exist
for dir_path in [Config.INPUT_DIR, Config.TEMP_DIR, Config.OUTPUT_DIR]:
    os.makedirs(dir_path, exist_ok=True)