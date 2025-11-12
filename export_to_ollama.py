import os
import subprocess
import sys
from pathlib import Path

MODEL_NAME = "qwen3-4b-diplomacy-lora-merged"
GGUF_FILE = f"{MODEL_NAME}.BF16.gguf"
OLLAMA_MODEL_NAME = "qwen3-diplomacy"
MERGED_MODEL_DIR = Path(f"./{MODEL_NAME}")
EXPORT_GGUF_SCRIPT = Path("./export_to_gguf.py")
VENV_PYTHON = Path("../.venv/bin/python")
MODELFILE_NAME = "Modelfile"

def run_command(command, check=True, cwd=None, capture_output=False):
    try:
        result = subprocess.run(command, check=check, cwd=cwd, capture_output=capture_output, text=True)
        if capture_output:
            return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error: Command failed: {' '.join(command)}")
        if e.stderr:
            print(e.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print(f"Error: Command not found or executable path is wrong: {' '.join(command)}")
        sys.exit(1)

def create_modelfile():
    modelfile_content = f"""FROM ./{GGUF_FILE}

TEMPLATE \"\"\"<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
\"\"\"

PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096

SYSTEM \"\"\"You are a strategic AI agent playing Diplomacy. Output JSON only.

For orders:
PARSABLE OUTPUT:
{{
  "orders": ["A PAR - BUR", "F BRE H"]
}}

For messages:
[
  {{
    "message_type": "private",
    "recipient": "GERMANY",
    "content": "Message text"
  }}
]\"\"\"
"""
    with open(MODELFILE_NAME, "w") as f:
        f.write(modelfile_content)

def main():
    os.chdir(Path(__file__).parent)

    if not MERGED_MODEL_DIR.is_dir():
        print(f"Error: Merged model directory {MERGED_MODEL_DIR} not found. Run training first.")
        sys.exit(1)

    # Step 2: Export to GGUF format
    if Path(GGUF_FILE).is_file():
        filesize = run_command(["du", "-h", GGUF_FILE], capture_output=True).split()[0]
        print(f"GGUF file exists: {GGUF_FILE} ({filesize}). Skipping export.")
    else:
        print("Exporting model to GGUF format...")
        
        if not EXPORT_GGUF_SCRIPT.is_file():
            print(f"Error: Export script {EXPORT_GGUF_SCRIPT} not found.")
            sys.exit(1)

        if not VENV_PYTHON.is_file():
            print(f"Error: Python executable {VENV_PYTHON} not found.")
            sys.exit(1)

        os.environ['CUDA_VISIBLE_DEVICES'] = '1'
        run_command([str(VENV_PYTHON), str(EXPORT_GGUF_SCRIPT)])

        if not Path(GGUF_FILE).is_file():
            print(f"Error: GGUF file {GGUF_FILE} not found after export attempt.")
            sys.exit(1)
        
        filesize = run_command(["du", "-h", GGUF_FILE], capture_output=True).split()[0]
        print(f"GGUF export complete: {GGUF_FILE} ({filesize}).")

    # Step 3: Create Modelfile
    create_modelfile()

    # Step 4: Delete old Ollama model if exists
    subprocess.run(["ollama", "rm", OLLAMA_MODEL_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Step 5: Create new Ollama model
    print(f"Creating Ollama model: {OLLAMA_MODEL_NAME}...")
    run_command(["ollama", "create", OLLAMA_MODEL_NAME, "-f", MODELFILE_NAME])

    # Step 6: Verify model exists
    output = run_command(["ollama", "list"], capture_output=True)
    if OLLAMA_MODEL_NAME not in output:
        print(f"Error: Model {OLLAMA_MODEL_NAME} not found in Ollama list.")
        sys.exit(1)
    
    print(f"Model {OLLAMA_MODEL_NAME} created successfully.")

    # Step 7: Quick test
    test_query = "You are playing as France. Generate orders for your units: A PAR, F BRE, A MAR. Respond with PARSABLE OUTPUT JSON only."
    test_command = ["ollama", "run", OLLAMA_MODEL_NAME, test_query, "--verbose"]
    
    try:
        result = subprocess.run(test_command, check=True, capture_output=True, text=True)
        print("Quick test response (first 20 lines):")
        print('\n'.join(result.stdout.splitlines()[:20]))
    except subprocess.CalledProcessError as e:
        print(f"Error: Quick test failed: {e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    main()