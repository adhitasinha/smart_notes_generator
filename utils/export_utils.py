import os
from fpdf import FPDF
from docx import Document
from docx.shared import Inches
import markdown
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class NotesExporter:
    def __init__(self, output_dir: str = 'data/output'):
        """
        Initialize notes exporter
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def export_to_txt(self, content: Dict, filename: str) -> str:
        """
        Export notes to plain text file
        
        Args:
            content: Notes content dictionary
            filename: Output filename (without extension)
            
        Returns:
            Path to created file
        """
        try:
            output_path = os.path.join(self.output_dir, f"{filename}.txt")
            
            with open(output_path, 'w', encoding='utf-8') as f:
                # Write title
                if 'title' in content:
                    f.write(f"{content['title']}\n")
                    f.write("=" * len(content['title']) + "\n\n")
                
                # Write summary
                if 'summary' in content:
                    f.write("SUMMARY\n")
                    f.write("-" * 7 + "\n")
                    f.write(f"{content['summary']}\n\n")
                
                # Write key points
                if 'key_points' in content:
                    f.write("KEY POINTS\n")
                    f.write("-" * 10 + "\n")
                    for point in content['key_points']:
                        f.write(f"{point}\n")
                    f.write("\n")
                
                # Write topics
                if 'topics' in content:
                    f.write("DETAILED NOTES\n")
                    f.write("-" * 14 + "\n")
                    for i, topic in enumerate(content['topics']):
                        f.write(f"\n{topic['heading']}\n")
                        f.write("-" * len(topic['heading']) + "\n")
                        f.write(f"{topic['content']}\n")
            
            logger.info(f"Text file exported: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Text export failed: {e}")
            raise
    
    def export_to_pdf(self, content: Dict, filename: str) -> str:
        """
        Export notes to PDF file
        
        Args:
            content: Notes content dictionary
            filename: Output filename (without extension)
            
        Returns:
            Path to created file
        """
        try:
            output_path = os.path.join(self.output_dir, f"{filename}.pdf")
            
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font('Arial', 'B', 16)
            
            # Title
            if 'title' in content:
                pdf.cell(0, 10, content['title'], ln=True, align='C')
                pdf.ln(10)
            
            # Summary
            if 'summary' in content:
                pdf.set_font('Arial', 'B', 14)
                pdf.cell(0, 10, 'Summary', ln=True)
                pdf.set_font('Arial', '', 12)
                
                # Handle multi-line text
                summary_lines = self._split_text_for_pdf(content['summary'], 80)
                for line in summary_lines:
                    pdf.cell(0, 6, line, ln=True)
                pdf.ln(5)
            
            # Key Points
            if 'key_points' in content:
                pdf.set_font('Arial', 'B', 14)
                pdf.cell(0, 10, 'Key Points', ln=True)
                pdf.set_font('Arial', '', 12)
                
                for point in content['key_points']:
                    point_lines = self._split_text_for_pdf(point, 75)
                    for line in point_lines:
                        pdf.cell(0, 6, line, ln=True)
                pdf.ln(5)
            
            # Topics
            if 'topics' in content:
                pdf.set_font('Arial', 'B', 14)
                pdf.cell(0, 10, 'Detailed Notes', ln=True)
                
                for topic in content['topics']:
                    pdf.set_font('Arial', 'B', 12)
                    pdf.cell(0, 8, topic['heading'], ln=True)
                    pdf.set_font('Arial', '', 11)
                    
                    content_lines = self._split_text_for_pdf(topic['content'], 85)
                    for line in content_lines:
                        pdf.cell(0, 5, line, ln=True)
                    pdf.ln(3)
            
            pdf.output(output_path)
            logger.info(f"PDF file exported: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"PDF export failed: {e}")
            raise
    
    def export_to_markdown(self, content: Dict, filename: str) -> str:
        """
        Export notes to Markdown file
        
        Args:
            content: Notes content dictionary
            filename: Output filename (without extension)
            
        Returns:
            Path to created file
        """
        try:
            output_path = os.path.join(self.output_dir, f"{filename}.md")
            
            with open(output_path, 'w', encoding='utf-8') as f:
                # Title
                if 'title' in content:
                    f.write(f"# {content['title']}\n\n")
                
                # Summary
                if 'summary' in content:
                    f.write("## Summary\n\n")
                    f.write(f"{content['summary']}\n\n")
                
                # Key Points
                if 'key_points' in content:
                    f.write("## Key Points\n\n")
                    for point in content['key_points']:
                        f.write(f"{point}\n")
                    f.write("\n")
                
                # Topics
                if 'topics' in content:
                    f.write("## Detailed Notes\n\n")
                    for topic in content['topics']:
                        f.write(f"### {topic['heading']}\n\n")
                        f.write(f"{topic['content']}\n\n")
            
            logger.info(f"Markdown file exported: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Markdown export failed: {e}")
            raise
    
    def export_to_docx(self, content: Dict, filename: str) -> str:
        """
        Export notes to Word document
        
        Args:
            content: Notes content dictionary
            filename: Output filename (without extension)
            
        Returns:
            Path to created file
        """
        try:
            output_path = os.path.join(self.output_dir, f"{filename}.docx")
            
            doc = Document()
            
            # Title
            if 'title' in content:
                title = doc.add_heading(content['title'], 0)
                title.alignment = 1  # Center alignment
            
            # Summary
            if 'summary' in content:
                doc.add_heading('Summary', level=1)
                doc.add_paragraph(content['summary'])
            
            # Key Points
            if 'key_points' in content:
                doc.add_heading('Key Points', level=1)
                for point in content['key_points']:
                    doc.add_paragraph(point, style='List Bullet')
            
            # Topics
            if 'topics' in content:
                doc.add_heading('Detailed Notes', level=1)
                for topic in content['topics']:
                    doc.add_heading(topic['heading'], level=2)
                    doc.add_paragraph(topic['content'])
            
            doc.save(output_path)
            logger.info(f"Word document exported: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Word document export failed: {e}")
            raise
    
    def _split_text_for_pdf(self, text: str, max_chars: int) -> List[str]:
        """
        Split text into lines for PDF export
        
        Args:
            text: Input text
            max_chars: Maximum characters per line
            
        Returns:
            List of text lines
        """
        words = text.split()
        lines = []
        current_line = ""
        
        for word in words:
            if len(current_line) + len(word) + 1 <= max_chars:
                current_line += word + " "
            else:
                if current_line:
                    lines.append(current_line.strip())
                current_line = word + " "
        
        if current_line:
            lines.append(current_line.strip())
        
        return lines
    
    def export_all_formats(self, content: Dict, base_filename: str) -> Dict[str, str]:
        """
        Export notes to all supported formats
        
        Args:
            content: Notes content dictionary
            base_filename: Base filename (without extension)
            
        Returns:
            Dictionary mapping format names to file paths
        """
        export_results = {}
        
        formats = {
            'txt': self.export_to_txt,
            'pdf': self.export_to_pdf,
            'markdown': self.export_to_markdown,
            'docx': self.export_to_docx
        }
        
        for format_name, export_func in formats.items():
            try:
                file_path = export_func(content, base_filename)
                export_results[format_name] = file_path
            except Exception as e:
                logger.error(f"Failed to export {format_name}: {e}")
                export_results[format_name] = None
        
        return export_results

