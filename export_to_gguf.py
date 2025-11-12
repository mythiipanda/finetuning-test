from unsloth import FastLanguageModel
import shutil
from pathlib import Path
import sys

MODEL_NAME = "qwen3-4b-diplomacy-lora-merged"
GGUF_OUTPUT_FILE = f"{MODEL_NAME}.gguf"
TEMP_HF_DIR = "qwen3-diplomacy-temp"

def main():
    print(f"Loading model: {MODEL_NAME}")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_NAME,
            max_seq_length=4096,
            dtype=None,
            load_in_4bit=False,
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Temporary HF Save (Required for GGUF conversion)
    if Path(TEMP_HF_DIR).exists():
        shutil.rmtree(TEMP_HF_DIR)
    
    model.save_pretrained(TEMP_HF_DIR)
    tokenizer.save_pretrained(TEMP_HF_DIR)

    # GGUF Conversion
    print(f"Converting to GGUF: {GGUF_OUTPUT_FILE}")
    
    if Path(GGUF_OUTPUT_FILE).exists():
        Path(GGUF_OUTPUT_FILE).unlink()
    
    model.save_pretrained_gguf(
        GGUF_OUTPUT_FILE,
        tokenizer,
    )

    # Cleanup
    shutil.rmtree(TEMP_HF_DIR)
    print("GGUF export complete.")

if __name__ == "__main__":
    main()