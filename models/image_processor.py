import torch
import torch.nn as nn
from torchvision import transforms, models
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
import io
import logging
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

class ImageProcessor:
    def __init__(self, device: Optional[str] = None):
        """
        Initialize image processing components
        
        Args:
            device: Device to use ('cpu', 'cuda', or None for auto-detection)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained image feature extractor
        self.feature_extractor = self._load_feature_extractor()
        
        # Image preprocessing transforms
        self.transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Image processor initialized on {self.device}")
    
    def _load_feature_extractor(self) -> nn.Module:
        """
        Load pre-trained CNN for feature extraction
        
        Returns:
            Feature extraction model
        """
        try:
            # Use ResNet-50 as feature extractor
            model = models.resnet50(pretrained=True)
            # Remove classification layer
            model = nn.Sequential(*list(model.children())[:-1])
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            logger.error(f"Failed to load feature extractor: {e}")
            raise
    
    def extract_text_from_pdf(self, pdf_path: str) -> Dict:
        """
        Extract text and images from PDF slides
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary containing extracted content
        """
        try:
            logger.info(f"Processing PDF: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            extracted_content = {
                'pages': [],
                'total_text': '',
                'images': []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text
                text = page.get_text()
                
                # Extract images
                image_list = page.get_images()
                page_images = []
                
                for img_index, img in enumerate(image_list):
                    try:
                        # Get image data
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            # Convert to PIL Image
                            img_data = pix.tobytes("ppm")
                            pil_img = Image.open(io.BytesIO(img_data))
                            
                            # Extract text from image using OCR
                            img_text = self.extract_text_from_image(pil_img)
                            
                            # Extract visual features
                            features = self.extract_image_features(pil_img)
                            
                            page_images.append({
                                'index': img_index,
                                'text': img_text,
                                'features': features.tolist() if features is not None else None
                            })
                        
                        pix = None
                    except Exception as e:
                        logger.warning(f"Failed to process image {img_index} on page {page_num}: {e}")
                
                page_content = {
                    'page_number': page_num + 1,
                    'text': text.strip(),
                    'images': page_images
                }
                
                extracted_content['pages'].append(page_content)
                extracted_content['total_text'] += text + '\n'
                extracted_content['images'].extend(page_images)
            
            doc.close()
            
            logger.info(f"PDF processing completed. Extracted {len(extracted_content['pages'])} pages")
            return extracted_content
            
        except Exception as e:
            logger.error(f"PDF processing failed: {e}")
            raise
    
    def extract_text_from_image(self, image: Image.Image) -> str:
        """
        Extract text from image using OCR
        
        Args:
            image: PIL Image object
            
        Returns:
            Extracted text
        """
        try:
            # Preprocess image for better OCR
            processed_img = self._preprocess_for_ocr(image)
            
            # Extract text using Tesseract
            text = pytesseract.image_to_string(
                processed_img,
                config='--oem 3 --psm 6'  # OCR Engine Mode 3, Page Segmentation Mode 6
            )
            
            return text.strip()
            
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return ""
    
    def _preprocess_for_ocr(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input PIL Image
            
        Returns:
            Preprocessed PIL Image
        """
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')
        
        # Resize if too small
        width, height = image.size
        if width < 300 or height < 300:
            scale_factor = max(300 / width, 300 / height)
            new_size = (int(width * scale_factor), int(height * scale_factor))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        return image
    
    def extract_image_features(self, image: Image.Image) -> Optional[torch.Tensor]:
        """
        Extract visual features from image using CNN
        
        Args:
            image: PIL Image object
            
        Returns:
            Feature tensor or None if extraction fails
        """
        try:
            # Preprocess image
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            input_tensor = self.transforms(image).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.feature_extractor(input_tensor)
                features = features.flatten()
            
            return features.cpu()
            
        except Exception as e:
            logger.warning(f"Feature extraction failed: {e}")
            return None
    
    def process_slide_images(self, image_paths: List[str]) -> List[Dict]:
        """
        Process multiple slide images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of processing results
        """
        results = []
        
        for img_path in image_paths:
            try:
                # Load image
                image = Image.open(img_path)
                
                # Extract text and features
                text = self.extract_text_from_image(image)
                features = self.extract_image_features(image)
                
                results.append({
                    'path': img_path,
                    'text': text,
                    'features': features.tolist() if features is not None else None,
                    'status': 'success'
                })
                
            except Exception as e:
                logger.error(f"Failed to process image {img_path}: {e}")
                results.append({
                    'path': img_path,
                    'text': '',
                    'features': None,
                    'status': 'failed',
                    'error': str(e)
                })
        
        return results
    
    def analyze_slide_content(self, extracted_content: Dict) -> Dict:
        """
        Analyze extracted slide content for key information
        
        Args:
            extracted_content: Content extracted from slides
            
        Returns:
            Analysis results
        """
        analysis = {
            'total_pages': len(extracted_content['pages']),
            'text_density': [],
            'key_concepts': [],
            'image_count': len(extracted_content['images'])
        }
        
        # Analyze each page
        for page in extracted_content['pages']:
            text = page['text']
            
            # Calculate text density
            word_count = len(text.split())
            analysis['text_density'].append(word_count)
            
            # Extract potential key concepts (simple keyword extraction)
            words = text.lower().split()
            # Filter out common words and short words
            keywords = [word for word in words 
                       if len(word) > 4 and word not in ['this', 'that', 'with', 'from', 'they']]
            analysis['key_concepts'].extend(keywords)
        
        # Count keyword frequency
        from collections import Counter
        concept_counts = Counter(analysis['key_concepts'])
        analysis['key_concepts'] = [concept for concept, count in concept_counts.most_common(10)]
        
        return analysis