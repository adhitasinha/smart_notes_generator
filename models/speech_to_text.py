import torch
import whisper
import librosa
import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class SpeechToTextModel:
    def __init__(self, model_name: str = 'base', device: Optional[str] = None):
        """
        Initialize Speech-to-Text model using Whisper
        
        Args:
            model_name: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
            device: Device to use ('cpu', 'cuda', or None for auto-detection)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Loading Whisper model '{model_name}' on {self.device}")
        
        try:
            self.model = whisper.load_model(model_name, device=self.device)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def transcribe_audio(self, audio_path: str, language: Optional[str] = None) -> Dict:
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en', 'es', 'fr') or None for auto-detection
            
        Returns:
            Dictionary containing transcription results
        """
        try:
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Load and preprocess audio
            audio = self._preprocess_audio(audio_path)
            
            # Transcribe
            options = {
                'language': language,
                'task': 'transcribe',
                'fp16': torch.cuda.is_available()
            }
            
            result = self.model.transcribe(audio, **options)
            
            # Extract segments with timestamps
            segments = []
            for segment in result.get('segments', []):
                segments.append({
                    'start': segment['start'],
                    'end': segment['end'],
                    'text': segment['text'].strip(),
                    'confidence': getattr(segment, 'avg_logprob', 0.0)
                })
            
            transcription_result = {
                'text': result['text'],
                'segments': segments,
                'language': result.get('language', 'unknown'),
                'duration': len(audio) / 16000  # Assuming 16kHz sample rate
            }
            
            logger.info(f"Transcription completed. Duration: {transcription_result['duration']:.2f}s")
            return transcription_result
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
    
    def _preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Preprocess audio file for transcription
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio array
        """
        try:
            # Load audio with librosa (handles various formats)
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            # Remove silence from beginning and end
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            return audio
            
        except Exception as e:
            logger.error(f"Audio preprocessing failed: {e}")
            raise
    
    def batch_transcribe(self, audio_files: list, language: Optional[str] = None) -> list:
        """
        Transcribe multiple audio files
        
        Args:
            audio_files: List of audio file paths
            language: Language code or None for auto-detection
            
        Returns:
            List of transcription results
        """
        results = []
        for audio_file in audio_files:
            try:
                result = self.transcribe_audio(audio_file, language)
                results.append({
                    'file': audio_file,
                    'result': result,
                    'status': 'success'
                })
            except Exception as e:
                logger.error(f"Failed to transcribe {audio_file}: {e}")
                results.append({
                    'file': audio_file,
                    'result': None,
                    'status': 'failed',
                    'error': str(e)
                })
        return results