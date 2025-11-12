import subprocess
import sys

def test_ollama_model():
    test_queries = [
        "Move my army from Paris to Burgundy",
        "Send a proposal to Germany about an alliance",
        "Analyze threats in the Mediterranean",
        "Hold position with my fleet in London",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"--- Test {i}: {query} ---")
        
        try:
            result = subprocess.run(
                ["ollama", "run", "qwen3-diplomacy", query],
                capture_output=True,
                text=True,
                check=True
            )
            print(result.stdout.strip())
        except subprocess.CalledProcessError as e:
            print(f"Error running Ollama test: {e.stderr.strip()}")
            sys.exit(1)

if __name__ == "__main__":
    test_ollama_model()