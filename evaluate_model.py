from unsloth import FastLanguageModel
import torch
import json
from pathlib import Path
from collections import defaultdict
import re
import sys

BASE_MODEL_NAME = "Qwen/Qwen3-4B"
FINETUNED_MODEL_PATH = "qwen3-4b-diplomacy-lora-merged"
VAL_DATA_PATH = "data/validation.json"

def load_model(model_name_or_path):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name_or_path,
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer

def load_validation_data():
    try:
        with open(VAL_DATA_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: {VAL_DATA_PATH} not found.")
        return []

def evaluate_example(example, model, tokenizer):
    messages = example["messages"][:-1]
    
    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=False
        )
        
        cleaned = response.strip()
        cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL)
        cleaned = cleaned.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

        example_type = example["metadata"]["type"]
        
        # ORDERS VALIDATION
        if example_type in ["orders", "formatting"]:
            match = re.search(r'PARSABLE OUTPUT:\s*(\{.*?\})', cleaned, re.DOTALL)
            if not match:
                match = re.search(r'(\{.*?\})', cleaned, re.DOTALL)
            
            if not match:
                return {"correct": False, "error": "No JSON found"}
            
            try:
                data = json.loads(match.group(1).strip())
                
                if "orders" not in data:
                    return {"correct": False, "error": "Missing 'orders' key"}
                
                orders = data["orders"]
                
                if not isinstance(orders, list):
                    return {"correct": False, "error": "orders not a list"}
                
                for order in orders:
                    if not isinstance(order, str) or len(order.split()) < 2:
                        return {"correct": False, "error": f"Invalid order format: {order}"}
                
                return {"correct": True, "predicted": f"{len(orders)} orders"}
                
            except json.JSONDecodeError as e:
                return {"correct": False, "error": f"JSON error: {str(e)}"}
        
        # MESSAGES VALIDATION
        elif example_type == "negotiation":
            match = re.search(r'(\[.*?\])', cleaned, re.DOTALL)
            if not match:
                return {"correct": False, "error": "No JSON array"}
            
            try:
                data = json.loads(match.group(1).strip())
                
                if not isinstance(data, list):
                    return {"correct": False, "error": "Not a list"}
                
                for msg in data:
                    if not isinstance(msg, dict):
                        return {"correct": False, "error": "Message not object"}
                    
                    if "message_type" not in msg or "content" not in msg:
                        return {"correct": False, "error": "Missing required fields"}
                    
                    if msg["message_type"] == "private" and "recipient" not in msg:
                        return {"correct": False, "error": "Missing recipient for private message"}
                
                return {"correct": True, "predicted": f"{len(data)} messages"}
                
            except json.JSONDecodeError as e:
                return {"correct": False, "error": f"JSON error: {str(e)}"}
        
        else:
            return {"correct": False, "error": f"Unknown type: {example_type}"}

    except Exception as e:
        return {"correct": False, "error": f"Runtime error: {str(e)}"}

def run_evaluation(model_name, model, tokenizer, val_data):
    results = {
        "model_name": model_name,
        "correct": 0,
        "total": 0,
        "by_type": defaultdict(lambda: {"correct": 0, "total": 0}),
        "failures": []
    }

    for example in val_data:
        result = evaluate_example(example, model, tokenizer)
        results["total"] += 1
        
        if result["correct"]:
            results["correct"] += 1
        else:
            results["failures"].append({
                "type": example["metadata"]["type"],
                "error": result.get("error", "Unknown"),
            })
        
        example_type = example["metadata"]["type"]
        results["by_type"][example_type]["total"] += 1
        if result["correct"]:
            results["by_type"][example_type]["correct"] += 1

    if results["total"] == 0:
        return 0.0

    accuracy = (results["correct"] / results["total"]) * 100
    
    print(f"--- RESULTS: {model_name} ---")
    print(f"Overall Accuracy: {accuracy:.1f}% ({results['correct']}/{results['total']})")
    
    for type_name, stats in sorted(results["by_type"].items()):
        if stats["total"] > 0:
            type_acc = (stats["correct"] / stats["total"]) * 100
            print(f"  {type_name:20s}: {type_acc:5.1f}% ({stats['correct']}/{stats['total']})")

    # Save results
    safe_name = model_name.lower().replace(" ", "_")
    output_path = Path(f"eval_{safe_name}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    return accuracy

def main():
    val_data = load_validation_data()
    if not val_data:
        sys.exit(1)

    ft_acc = 0.0
    base_acc = 0.0

    try:
        print("Testing FINETUNED model...")
        ft_model, ft_tok = load_model(FINETUNED_MODEL_PATH)
        ft_acc = run_evaluation("Finetuned", ft_model, ft_tok, val_data)
    except Exception as e:
        print(f"Skipped finetuned model: {e}")

    try:
        print("Testing BASE model...")
        base_model, base_tok = load_model(BASE_MODEL_NAME)
        base_acc = run_evaluation("Base", base_model, base_tok, val_data)
    except Exception as e:
        print(f"Skipped base model: {e}")
    
    print("\n--- COMPARISON ---")
    print(f"Finetuned: {ft_acc:.1f}%")
    print(f"Base:      {base_acc:.1f}%")
    print(f"Improvement: +{ft_acc - base_acc:.1f}%")

if __name__ == "__main__":
    main()