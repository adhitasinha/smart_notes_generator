import google.generativeai as genai
from typing import Dict, List, Optional
import logging
import time

logger = logging.getLogger(__name__)

class GeminiClient:
    def __init__(self, api_key: str):
        """
        Initialize Gemini API client
        
        Args:
            api_key: Gemini API key
        """
        self.api_key = api_key
        genai.configure(api_key=api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel('gemini-pro')
        
        logger.info("Gemini client initialized")
    
    def enhance_notes(self, notes: str, context: Optional[str] = None) -> Dict:
        """
        Enhance notes with additional context and improvements
        
        Args:
            notes: Original notes text
            context: Additional context information
            
        Returns:
            Enhanced notes with improvements
        """
        try:
            prompt = self._create_enhancement_prompt(notes, context)
            
            response = self.model.generate_content(prompt)
            
            return {
                'enhanced_notes': response.text,
                'original_notes': notes,
                'enhancement_applied': True
            }
            
        except Exception as e:
            logger.error(f"Notes enhancement failed: {e}")
            return {
                'enhanced_notes': notes,
                'original_notes': notes,
                'enhancement_applied': False,
                'error': str(e)
            }
    
    def _create_enhancement_prompt(self, notes: str, context: Optional[str] = None) -> str:
        """
        Create prompt for notes enhancement
        
        Args:
            notes: Original notes
            context: Additional context
            
        Returns:
            Enhancement prompt
        """
        prompt = f"""
        Please enhance the following lecture notes by:
        1. Adding missing context and explanations for technical terms
        2. Improving structure and organization
        3. Adding relevant examples or analogies where appropriate
        4. Ensuring clarity and readability
        5. Adding key definitions for important concepts
        
        Original Notes:
        {notes}
        """
        
        if context:
            prompt += f"\n\nAdditional Context:\n{context}"
        
        prompt += """
        
        Please provide enhanced notes that are:
        - Well-structured with clear headings
        - Include brief definitions for technical terms
        - More comprehensive but still concise
        - Easy to understand and study from
        """
        
        return prompt
    
    def generate_study_questions(self, notes: str) -> Dict:
        """
        Generate study questions from notes
        
        Args:
            notes: Input notes text
            
        Returns:
            Generated study questions
        """
        try:
            prompt = f"""
            Based on the following lecture notes, generate 10 study questions that would help a student review and understand the material. Include a mix of:
            - Conceptual questions
            - Application questions
            - Critical thinking questions
            
            Notes:
            {notes}
            
            Please format the questions as a numbered list.
            """
            
            response = self.model.generate_content(prompt)
            
            return {
                'questions': response.text,
                'generated': True
            }
            
        except Exception as e:
            logger.error(f"Question generation failed: {e}")
            return {
                'questions': "Unable to generate study questions at this time.",
                'generated': False,
                'error': str(e)
            }
    
    def add_contextual_information(self, topic: str, notes: str) -> Dict:
        """
        Add contextual information about a specific topic
        
        Args:
            topic: Main topic or subject
            notes: Existing notes
            
        Returns:
            Notes with added context
        """
        try:
            prompt = f"""
            Given the topic "{topic}" and the following notes, please add relevant contextual information such as:
            - Historical background
            - Real-world applications
            - Related concepts
            - Important figures or researchers
            - Current developments
            
            Notes:
            {notes}
            
            Please integrate this information naturally into the existing notes structure.
            """
            
            response = self.model.generate_content(prompt)
            
            return {
                'contextualized_notes': response.text,
                'context_added': True
            }
            
        except Exception as e:
            logger.error(f"Context addition failed: {e}")
            return {
                'contextualized_notes': notes,
                'context_added': False,
                'error': str(e)
            }
    
    def create_summary_with_key_points(self, full_content: str) -> Dict:
        """
        Create a structured summary with key points
        
        Args:
            full_content: Full lecture content
            
        Returns:
            Structured summary
        """
        try:
            prompt = f"""
            Please create a structured summary of the following lecture content with:
            
            1. Main Topic/Title
            2. Executive Summary (2-3 sentences)
            3. Key Points (bullet points of main ideas)
            4. Important Concepts (with brief definitions)
            5. Takeaways (actionable insights)
            
            Content:
            {full_content}
            
            Format the response in a clear, organized manner suitable for study notes.
            """
            
            response = self.model.generate_content(prompt)
            
            return {
                'structured_summary': response.text,
                'summary_created': True
            }
            
        except Exception as e:
            logger.error(f"Structured summary creation failed: {e}")
            return {
                'structured_summary': f"Summary of lecture content:\n{full_content[:500]}...",
                'summary_created': False,
                'error': str(e)
            }