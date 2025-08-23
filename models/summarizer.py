import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    pipeline, BartForConditionalGeneration, T5ForConditionalGeneration
)
from typing import List, Dict, Optional
import logging
import re

logger = logging.getLogger(__name__)

class TextSummarizer:
    def __init__(self, model_name: str = 'facebook/bart-large-cnn', device: Optional[str] = None):
        """
        Initialize text summarization model
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ('cpu', 'cuda', or None for auto-detection)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        logger.info(f"Loading summarization model '{model_name}' on {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to(self.device)
            
            # Create pipeline
            self.pipeline = pipeline(
                'summarization',
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == 'cuda' else -1
            )
            
            logger.info("Summarization model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load summarization model: {e}")
            raise
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 30,
                      num_beams: int = 4, length_penalty: float = 2.0) -> Dict:
        """
        Summarize input text
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            num_beams: Number of beams for beam search
            length_penalty: Length penalty for beam search
            
        Returns:
            Dictionary containing summary and metadata
        """
        try:
            if not text or len(text.strip()) < 50:
                return {
                    'summary': text,
                    'original_length': len(text),
                    'summary_length': len(text),
                    'compression_ratio': 1.0
                }
            
            # Preprocess text
            cleaned_text = self._preprocess_text(text)
            
            # Check if text is too long and needs chunking
            max_input_length = self.tokenizer.model_max_length - 100  # Buffer for special tokens
            
            if len(self.tokenizer.encode(cleaned_text)) > max_input_length:
                # Chunk the text and summarize each chunk
                summaries = self._chunk_and_summarize(
                    cleaned_text, max_length, min_length, num_beams, length_penalty
                )
                final_summary = ' '.join(summaries)
            else:
                # Summarize directly
                result = self.pipeline(
                    cleaned_text,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    do_sample=False
                )
                final_summary = result[0]['summary_text']
            
            return {
                'summary': final_summary,
                'original_length': len(text),
                'summary_length': len(final_summary),
                'compression_ratio': len(final_summary) / len(text) if text else 0
            }
            
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            raise
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text before summarization
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might confuse the model
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        
        # Ensure proper sentence endings
        text = re.sub(r'(?<=[a-zA-Z])\s+(?=[A-Z])', '. ', text)
        
        return text.strip()
    
    def _chunk_and_summarize(self, text: str, max_length: int, min_length: int,
                           num_beams: int, length_penalty: float) -> List[str]:
        """
        Chunk long text and summarize each chunk
        
        Args:
            text: Input text
            max_length: Maximum summary length per chunk
            min_length: Minimum summary length per chunk
            num_beams: Number of beams for beam search
            length_penalty: Length penalty for beam search
            
        Returns:
            List of summaries for each chunk
        """
        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Group sentences into chunks
        chunks = []
        current_chunk = []
        current_length = 0
        max_chunk_tokens = self.tokenizer.model_max_length - 100
        
        for sentence in sentences:
            sentence_length = len(self.tokenizer.encode(sentence))
            
            if current_length + sentence_length > max_chunk_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        # Summarize each chunk
        summaries = []
        for chunk in chunks:
            try:
                result = self.pipeline(
                    chunk,
                    max_length=max_length,
                    min_length=max(min_length, len(chunk.split()) // 4),
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    do_sample=False
                )
                summaries.append(result[0]['summary_text'])
            except Exception as e:
                logger.warning(f"Failed to summarize chunk: {e}")
                # Fallback: use first few sentences of the chunk
                chunk_sentences = chunk.split('. ')[:3]
                summaries.append('. '.join(chunk_sentences))
        
        return summaries
    
    def create_structured_notes(self, summary: str, original_segments: Optional[List] = None) -> Dict:
        """
        Create structured notes from summary
        
        Args:
            summary: Summarized text
            original_segments: Optional original text segments with timestamps
            
        Returns:
            Dictionary containing structured notes
        """
        # Split summary into key points
        sentences = re.split(r'(?<=[.!?])\s+', summary)
        
        # Group sentences into topics (simple heuristic)
        topics = []
        current_topic = []
        
        for sentence in sentences:
            if len(current_topic) >= 3:  # Max 3 sentences per topic
                topics.append(current_topic)
                current_topic = [sentence]
            else:
                current_topic.append(sentence)
        
        if current_topic:
            topics.append(current_topic)
        
        # Create structured output
        structured_notes = {
            'title': 'Lecture Notes',
            'summary': summary,
            'key_points': [],
            'topics': []
        }
        
        # Extract key points (first sentence of each topic)
        for i, topic in enumerate(topics):
            structured_notes['key_points'].append(f"• {topic[0]}")
            structured_notes['topics'].append({
                'heading': f"Topic {i+1}",
                'content': ' '.join(topic)
            })
        
        return structured_notes