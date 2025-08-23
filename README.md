# 📚 Smart Notes Generator

An AI-powered application that transforms lecture recordings and slides into comprehensive, structured study notes using deep learning models and advanced AI enhancement.


## ✨ Features

- **🎵 Audio Transcription**: Convert lecture recordings to text using OpenAI Whisper
- **📄 Slide Processing**: Extract text and images from PDF slides using OCR
- **📝 Smart Summarization**: Create structured summaries using BART/T5 models
- **🤖 AI Enhancement**: Improve notes with contextual information using Gemini API
- **💾 Multi-format Export**: Export notes as TXT, PDF, Markdown, or Word documents
- **🌐 Web Interface**: User-friendly Streamlit interface
- **⚡ GPU Acceleration**: Automatic GPU detection for faster processing
- **🔒 Privacy-First**: All processing happens locally (except AI enhancement)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended)
- Internet connection (for model downloads and API calls)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/smart-notes-generator.git
   cd smart-notes-generator
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or use the automated installer:
   ```bash
   python install_packages.py
   ```

3. **Install Tesseract OCR**
   
   **Windows**: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
   
   **macOS**: 
   ```bash
   brew install tesseract
   ```
   
   **Linux**: 
   ```bash
   sudo apt-get install tesseract-ocr
   ```

4. **Configure environment**
   ```bash
   # Copy environment template
   cp .env.example .env
   
   # Edit .env and add your Gemini API key (optional)
   ```

5. **Run the application**
   ```bash
   streamlit run main.py
   ```

6. **Open your browser** and navigate to `http://localhost:8501`

## 🎯 Usage

1. **Upload Files**: Upload your lecture audio file (MP3, WAV, etc.) and/or PDF slides
2. **Configure Options**: Choose whether to use AI enhancement (requires Gemini API key)
3. **Generate Notes**: Click "Generate Smart Notes" and wait for processing
4. **Download Results**: Download your notes in your preferred format (TXT, PDF, Markdown, Word)

### Supported File Formats

**Input:**
- Audio: MP3, WAV, M4A, FLAC, OGG
- Slides: PDF files

**Output:**
- Plain Text (.txt)
- PDF (.pdf)
- Markdown (.md)
- Microsoft Word (.docx)

## 🏗️ Architecture

```
smart_notes_generator/
├── main.py                 # Streamlit web application
├── config.py              # Configuration settings
├── models/                 # AI model implementations
│   ├── speech_to_text.py  # Whisper-based transcription
│   ├── summarizer.py      # BART/T5 summarization
│   └── image_processor.py # OCR and image processing
├── utils/                  # Utility functions
│   ├── gemini_client.py   # AI enhancement
│   ├── export_utils.py    # Multi-format export
│   ├── audio_utils.py     # Audio preprocessing
│   └── pdf_utils.py       # PDF processing
└── data/                   # Data directories
    ├── input/             # Input files
    ├── temp/              # Temporary processing files
    └── output/            # Generated notes
```

## ⚙️ Configuration

### Environment Variables (.env)

```bash
# Gemini API Key (optional - for AI enhancement)
GEMINI_API_KEY=your_api_key_here

# Model Configuration
WHISPER_MODEL=base          # tiny, base, small, medium, large
SUMMARIZATION_MODEL=facebook/bart-large-cnn

# Processing Settings
MAX_AUDIO_LENGTH=1800       # 30 minutes
SUMMARY_MAX_LENGTH=150
SUMMARY_MIN_LENGTH=30
```

### Getting API Keys

**Gemini API** (for AI enhancement):
1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create an API key
3. Add it to your `.env` file

## 🔧 Advanced Usage

### Custom Models

You can configure different models in `config.py`:

```python
# Use larger Whisper model for better accuracy
WHISPER_MODEL = 'large'

# Use different summarization model
SUMMARIZATION_MODEL = 'facebook/bart-large-xsum'
```

### Batch Processing

For processing multiple files programmatically:

```python
from models.speech_to_text import SpeechToTextModel
from models.summarizer import TextSummarizer

# Initialize models
speech_model = SpeechToTextModel()
summarizer = TextSummarizer()

# Process multiple files
audio_files = ['lecture1.mp3', 'lecture2.mp3']
for audio_file in audio_files:
    result = speech_model.transcribe_audio(audio_file)
    summary = summarizer.summarize_text(result['text'])
    print(f"Processed: {audio_file}")
```

## 🛠️ Development

### Setting up Development Environment

1. **Clone and install**
   ```bash
   git clone https://github.com/adhitasinha/smart-notes-generator.git
   cd smart-notes-generator
   pip install -r requirements.txt
   ```

2. **Run setup script**
   ```bash
   python setup.py
   ```

3. **Run tests**
   ```bash
   python test_installation.py
   ```

### Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📊 Performance

| Model Size | RAM Usage | Processing Speed | Accuracy |
|------------|-----------|------------------|----------|
| Whisper Tiny | ~1GB | Fast | Good |
| Whisper Base | ~2GB | Medium | Better |
| Whisper Large | ~6GB | Slow | Best |

## 🐛 Troubleshooting

### Common Issues

**Model Download Fails**
- Check internet connection
- Ensure sufficient disk space (8GB+)
- Try using smaller models first

**Tesseract Not Found**
- Install Tesseract OCR
- Add to system PATH
- Run `python fix_tesseract.py`

**Memory Issues**
- Use smaller Whisper model (`WHISPER_MODEL=tiny`)
- Process shorter audio files
- Close other applications

**Import Errors**
- Ensure all files are in correct directories
- Check Python version (3.8+ required)
- Reinstall dependencies

### Getting Help

- 📖 Check the [Wiki](https://github.com/adhitasinha/smart-notes-generator/wiki)
- 🐛 Report bugs in [Issues](https://github.com/adhitasinha/smart-notes-generator/issues)
- 💬 Ask questions in [Discussions](https://github.com/adhitasinha/smart-notes-generator/discussions)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for text summarization
- [Google Gemini API](https://ai.google.dev/) for AI enhancement
- [Streamlit](https://streamlit.io/) for the web interface
- [PyTorch](https://pytorch.org/) for deep learning framework

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=adhitasinha/smart-notes-generator&type=Date)](https://star-history.com/adhitasinha/smart-notes-generator&Date)

---

**Made with ❤️ by [Adhita Sinha](https://github.com/adhitasinha)**