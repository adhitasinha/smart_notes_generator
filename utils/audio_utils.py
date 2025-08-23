import librosa
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class AudioProcessor:
    @staticmethod
    def validate_audio_file(file_path: str) -> bool:
        """
        Validate if audio file is readable
        
        Args:
            file_path: Path to audio file
            
        Returns:
            True if valid, False otherwise
        """
        try:
            audio, sr = librosa.load(file_path, duration=1.0)  # Load first second
            return len(audio) > 0
        except Exception as e:
            logger.error(f"Audio validation failed for {file_path}: {e}")
            return False
    
    @staticmethod
    def get_audio_info(file_path: str) -> dict:
        """
        Get basic information about audio file
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Dictionary with audio information
        """
        try:
            audio, sr = librosa.load(file_path)
            duration = len(audio) / sr
            
            return {
                'duration': duration,
                'sample_rate': sr,
                'channels': 1,  # librosa loads as mono by default
                'samples': len(audio),
                'valid': True
            }
        except Exception as e:
            logger.error(f"Failed to get audio info for {file_path}: {e}")
            return {'valid': False, 'error': str(e)}
    
    @staticmethod
    def preprocess_audio(file_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
        """
        Preprocess audio for speech recognition
        
        Args:
            file_path: Path to audio file
            target_sr: Target sample rate
            
        Returns:
            Tuple of (processed_audio, sample_rate)
        """
        try:
            # Load audio
            audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            # Remove silence
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            return audio, target_sr
        except Exception as e:
            logger.error(f"Audio preprocessing failed for {file_path}: {e}")
            raise