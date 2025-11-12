# src/data_processing.py

import whisper
import fitz  # PyMuPDF
import json
from pathlib import Path
import time

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extracts all text from a given PDF file."""
    text = ""
    print(f" Extracting text from {pdf_path.name}...")
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
        print(" PDF text extraction complete.")
        return text
    except Exception as e:
        print(f" Error extracting text from PDF: {e}")
        return ""

def transcribe_audio(audio_path: Path, model_name: str = "base") -> dict:
    """Transcribes an audio file using Whisper and returns the result with timestamps."""
    print(f"🎙️ Loading Whisper model '{model_name}'...")
    # You can choose other models like "tiny", "small", "medium", "large"
    # Larger models are more accurate but slower and require more VRAM.
    model = whisper.load_model(model_name)
    
    print(f"Transcribing {audio_path.name}... (This may take a while)")
    # The verbose=True option will print the transcription progress to the console.
    result = model.transcribe(str(audio_path), verbose=True)
    
    print("Audio transcription complete.")
    return result

def main():
    """Main function to process raw data files."""
    # Define the base path relative to this script's location
    base_path = Path(__file__).resolve().parent.parent
    raw_data_path = base_path / "data" / "raw"
    processed_data_path = base_path / "data" / "processed"
    

    audio_filename = "nvidia_audio.m4a"
    pdf_filename = "NVIDIAAn.pdf"
    # -----------------------------------------

    audio_file = raw_data_path / audio_filename
    pdf_file = raw_data_path / pdf_filename
    
    # Ensure the output directory exists
    processed_data_path.mkdir(exist_ok=True)
    
    start_time = time.time()
    
    # 1. Extract text from the official PDF transcript
    pdf_text = extract_text_from_pdf(pdf_file)
    
    # 2. Transcribe audio using Whisper
    transcription_result = transcribe_audio(audio_file)
    
    # 3. Structure the data
    processed_data = {
        "source_audio": audio_filename,
        "source_pdf": pdf_filename,
        "pdf_text": pdf_text,
        "whisper_transcription": transcription_result
    }
    
    # 4. Save the combined data to a JSON file
    output_filename = f"{audio_file.stem}_processed.json"
    output_path = processed_data_path / output_filename
    
    print(f" Saving processed data to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)
        
    end_time = time.time()
    print(f"Processing complete in {end_time - start_time:.2f} seconds.")
    print(f" Your processed file is ready at: {output_path}")

if __name__ == "__main__":
    main()