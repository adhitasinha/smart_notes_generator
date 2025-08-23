import streamlit as st
import os
import logging
from datetime import datetime
from config import Config
from models.speech_to_text import SpeechToTextModel
from models.summarizer import TextSummarizer
from models.image_processor import ImageProcessor
from utils.gemini_client import GeminiClient
from utils.export_utils import NotesExporter
from utils.audio_utils import AudioProcessor
from utils.pdf_utils import PDFProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SmartNotesGenerator:
    def __init__(self):
        """Initialize the Smart Notes Generator"""
        self.config = Config()
        self.setup_components()
    
    def setup_components(self):
        """Setup all model components"""
        try:
            # Initialize models
            self.speech_model = SpeechToTextModel(self.config.WHISPER_MODEL)
            self.summarizer = TextSummarizer(self.config.SUMMARIZATION_MODEL)
            self.image_processor = ImageProcessor()
            self.exporter = NotesExporter(self.config.OUTPUT_DIR)
            
            # Initialize Gemini client if API key is provided
            if self.config.GEMINI_API_KEY:
                self.gemini_client = GeminiClient(self.config.GEMINI_API_KEY)
            else:
                self.gemini_client = None
                logger.warning("Gemini API key not provided. AI enhancement features disabled.")
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Component initialization failed: {e}")
            raise
    
    def process_lecture(self, audio_file=None, pdf_file=None, enhance_with_ai=True):
        """
        Main processing pipeline
        
        Args:
            audio_file: Audio file path or uploaded file
            pdf_file: PDF file path or uploaded file
            enhance_with_ai: Whether to use AI enhancement
            
        Returns:
            Dictionary with processing results
        """
        results = {
            'transcription': None,
            'slide_content': None,
            'summary': None,
            'enhanced_notes': None,
            'exported_files': None
        }
        
        try:
            # Step 1: Process audio if provided
            if audio_file:
                st.info("🎵 Transcribing audio...")
                results['transcription'] = self.speech_model.transcribe_audio(audio_file)
                st.success(f"✅ Audio transcribed successfully! Duration: {results['transcription']['duration']:.1f}s")
            
            # Step 2: Process slides if provided
            if pdf_file:
                st.info("📄 Processing slides...")
                results['slide_content'] = self.image_processor.extract_text_from_pdf(pdf_file)
                st.success(f"✅ Slides processed! {results['slide_content']['total_pages']} pages extracted")
            
            # Step 3: Combine content
            combined_text = self._combine_content(results['transcription'], results['slide_content'])
            
            if not combined_text.strip():
                st.error("❌ No content to process. Please provide audio or PDF files.")
                return results
            
            # Step 4: Summarize content
            st.info("📝 Creating summary...")
            summary_result = self.summarizer.summarize_text(combined_text)
            results['summary'] = self.summarizer.create_structured_notes(
                summary_result['summary'],
                results['transcription']['segments'] if results['transcription'] else None
            )
            st.success("✅ Summary created successfully!")
            
            # Step 5: Enhance with AI if requested and available
            if enhance_with_ai and self.gemini_client:
                st.info("🤖 Enhancing notes with AI...")
                enhancement_result = self.gemini_client.enhance_notes(
                    results['summary']['summary'],
                    combined_text[:1000]  # Provide context
                )
                results['enhanced_notes'] = enhancement_result
                st.success("✅ Notes enhanced with AI!")
            
            # Step 6: Export notes
            st.info("💾 Exporting notes...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"lecture_notes_{timestamp}"
            
            # Use enhanced notes if available, otherwise use summary
            export_content = results['enhanced_notes'] if results['enhanced_notes'] and results['enhanced_notes']['enhancement_applied'] else results['summary']
            
            if results['enhanced_notes'] and results['enhanced_notes']['enhancement_applied']:
                # Format enhanced notes for export
                export_content = {
                    'title': 'Enhanced Lecture Notes',
                    'summary': results['enhanced_notes']['enhanced_notes'],
                    'key_points': ['• ' + line.strip() for line in results['enhanced_notes']['enhanced_notes'].split('\n') if line.strip().startswith('•') or line.strip().startswith('-')],
                    'topics': [{'heading': 'Enhanced Content', 'content': results['enhanced_notes']['enhanced_notes']}]
                }
            
            results['exported_files'] = self.exporter.export_all_formats(export_content, base_filename)
            st.success("✅ Notes exported successfully!")
            
            return results
            
        except Exception as e:
            logger.error(f"Processing failed: {e}")
            st.error(f"❌ Processing failed: {str(e)}")
            return results
    
    def _combine_content(self, transcription, slide_content):
        """
        Combine transcription and slide content
        
        Args:
            transcription: Transcription results
            slide_content: Slide extraction results
            
        Returns:
            Combined text content
        """
        combined = ""
        
        if transcription:
            combined += "LECTURE TRANSCRIPTION:\n"
            combined += transcription['text'] + "\n\n"
        
        if slide_content:
            combined += "SLIDE CONTENT:\n"
            combined += slide_content['total_text'] + "\n\n"
        
        return combined


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Smart Notes Generator",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📚 Smart Notes Generator")
    st.markdown("Transform your lectures into comprehensive, AI-enhanced study notes!")
    
    # Initialize the generator
    @st.cache_resource
    def load_generator():
        return SmartNotesGenerator()
    
    try:
        generator = load_generator()
    except Exception as e:
        st.error(f"Failed to initialize Smart Notes Generator: {e}")
        st.stop()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # API Key input
    gemini_key = st.sidebar.text_input(
        "Gemini API Key (Optional)",
        type="password",
        help="Enter your Gemini API key for AI-enhanced features"
    )
    
    if gemini_key:
        generator.config.GEMINI_API_KEY = gemini_key
        generator.gemini_client = GeminiClient(gemini_key)
    
    enhance_with_ai = st.sidebar.checkbox(
        "🤖 Enhance with AI",
        value=bool(generator.gemini_client),
        disabled=not generator.gemini_client
    )
    
    # Main interface
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("🎵 Audio Input")
        audio_file = st.file_uploader(
            "Upload lecture recording",
            type=['mp3', 'wav', 'm4a', 'flac', 'ogg'],
            help="Supported formats: MP3, WAV, M4A, FLAC, OGG"
        )
        
        if audio_file:
            st.audio(audio_file)
            # Save uploaded file temporarily
            temp_audio_path = os.path.join(generator.config.TEMP_DIR, audio_file.name)
            with open(temp_audio_path, 'wb') as f:
                f.write(audio_file.getbuffer())
            
            # Validate audio
            if AudioProcessor.validate_audio_file(temp_audio_path):
                audio_info = AudioProcessor.get_audio_info(temp_audio_path)
                st.success(f"✅ Valid audio file - Duration: {audio_info['duration']:.1f}s")
            else:
                st.error("❌ Invalid audio file")
                audio_file = None
    
    with col2:
        st.header("📄 Slides Input")
        pdf_file = st.file_uploader(
            "Upload presentation slides",
            type=['pdf'],
            help="Upload PDF slides for additional context"
        )
        
        if pdf_file:
            # Save uploaded file temporarily
            temp_pdf_path = os.path.join(generator.config.TEMP_DIR, pdf_file.name)
            with open(temp_pdf_path, 'wb') as f:
                f.write(pdf_file.getbuffer())
            
            # Validate PDF
            if PDFProcessor.validate_pdf(temp_pdf_path):
                pdf_info = PDFProcessor.get_pdf_info(temp_pdf_path)
                st.success(f"✅ Valid PDF file - {pdf_info['page_count']} pages")
            else:
                st.error("❌ Invalid PDF file")
                pdf_file = None
    
    # Processing button
    st.markdown("---")
    
    if st.button("🚀 Generate Smart Notes", type="primary", use_container_width=True):
        if not audio_file and not pdf_file:
            st.warning("⚠️ Please upload at least one file (audio or PDF) to generate notes.")
        else:
            # Process the lecture
            audio_path = temp_audio_path if audio_file else None
            pdf_path = temp_pdf_path if pdf_file else None
            
            with st.spinner("Processing your lecture..."):
                results = generator.process_lecture(
                    audio_file=audio_path,
                    pdf_file=pdf_path,
                    enhance_with_ai=enhance_with_ai
                )
            
            # Display results
            if results['summary'] or results['enhanced_notes']:
                st.markdown("---")
                st.header("📋 Generated Notes")
                
                # Show enhanced notes if available
                if results['enhanced_notes'] and results['enhanced_notes']['enhancement_applied']:
                    st.subheader("🤖 AI-Enhanced Notes")
                    st.markdown(results['enhanced_notes']['enhanced_notes'])
                elif results['summary']:
                    st.subheader("📝 Summary")
                    st.markdown(results['summary']['summary'])
                    
                    if results['summary']['key_points']:
                        st.subheader("🔑 Key Points")
                        for point in results['summary']['key_points']:
                            st.markdown(point)
                
                # Show download links
                if results['exported_files']:
                    st.markdown("---")
                    st.header("💾 Download Options")
                    
                    cols = st.columns(4)
                    formats = ['txt', 'pdf', 'markdown', 'docx']
                    format_labels = ['📄 Text', '📕 PDF', '📝 Markdown', '📘 Word']
                    
                    for i, (format_name, label) in enumerate(zip(formats, format_labels)):
                        if results['exported_files'].get(format_name):
                            with cols[i]:
                                with open(results['exported_files'][format_name], 'rb') as f:
                                    st.download_button(
                                        label=label,
                                        data=f.read(),
                                        file_name=os.path.basename(results['exported_files'][format_name]),
                                        mime=f"application/{format_name}" if format_name != 'txt' else 'text/plain'
                                    )
            
            # Show processing statistics
            if results['transcription'] or results['slide_content']:
                st.markdown("---")
                st.header("📊 Processing Statistics")
                
                col1, col2, col3 = st.columns(3)
                
                if results['transcription']:
                    with col1:
                        st.metric("Audio Duration", f"{results['transcription']['duration']:.1f}s")
                        st.metric("Language Detected", results['transcription']['language'])
                
                if results['slide_content']:
                    with col2:
                        st.metric("Slides Processed", results['slide_content']['total_pages'])
                        st.metric("Images Found", len(results['slide_content']['images']))
                
                if results['summary']:
                    with col3:
                        original_len = results['summary'].get('original_length', 0)
                        summary_len = results['summary'].get('summary_length', 0)
                        if original_len > 0:
                            compression = (1 - summary_len / original_len) * 100
                            st.metric("Compression Ratio", f"{compression:.1f}%")


if __name__ == "__main__":
    main()