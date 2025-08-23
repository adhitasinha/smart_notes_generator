import fitz  # PyMuPDF
from PIL import Image
import io
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class PDFProcessor:
    @staticmethod
    def validate_pdf(file_path: str) -> bool:
        """
        Validate if PDF file is readable
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            True if valid, False otherwise
        """
        try:
            doc = fitz.open(file_path)
            page_count = len(doc)
            doc.close()
            return page_count > 0
        except Exception as e:
            logger.error(f"PDF validation failed for {file_path}: {e}")
            return False
    
    @staticmethod
    def get_pdf_info(file_path: str) -> dict:
        """
        Get basic information about PDF file
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Dictionary with PDF information
        """
        try:
            doc = fitz.open(file_path)
            info = {
                'page_count': len(doc),
                'metadata': doc.metadata,
                'valid': True
            }
            doc.close()
            return info
        except Exception as e:
            logger.error(f"Failed to get PDF info for {file_path}: {e}")
            return {'valid': False, 'error': str(e)}