import json
import random
from pathlib import Path
from typing import List, Dict

ALL_LOCATIONS = [
    "PAR", "MAR", "BRE", "BUR", "GAS", "PIC",
    "BER", "MUN", "KIE", "RUH", "SIL", "PRU",
    "LON", "EDI", "LVP", "YOR", "WAL", "CLY",
    "ROM", "VEN", "NAP", "TUS", "PIE", "APU",
    "VIE", "BUD", "TRI", "TYR", "BOH", "GAL",
    "MOS", "WAR", "SEV", "STP", "UKR", "LVN",
    "CON", "ANK", "SMY", "ARM", "SYR",
    "BEL", "HOL", "DEN", "SWE", "NWY", "SPA", "POR", "TUN",
    "BUL", "GRE", "RUM", "SER", "ALB"
]

POWERS = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

def generate_order_training_examples(num_examples=250):
    examples = []
    
    for _ in range(num_examples):
        power = random.choice(POWERS)
        num_units = random.randint(2, 5)
        locations = random.sample(ALL_LOCATIONS, num_units * 2)
        
        orders = []
        for i in range(num_units):
            unit_type = random.choice(["A", "F"])
            loc1 = locations[i * 2]
            loc2 = locations[i * 2 + 1]
            
            order_type = random.choice(["move", "hold", "support", "convoy"])
            
            if order_type == "move":
                order = f"{unit_type} {loc1} - {loc2}"
            elif order_type == "hold":
                order = f"{unit_type} {loc1} H"
            elif order_type == "support":
                loc3 = random.choice(ALL_LOCATIONS)
                order = f"{unit_type} {loc1} S {random.choice(['A', 'F'])} {loc2} - {loc3}"
            else:
                if unit_type == "F":
                    order = f"F {loc1} C A {loc2} - {random.choice(ALL_LOCATIONS)}"
                else:
                    order = f"A {loc1} - {loc2}"
            
            orders.append(order)
        
        unit_list = ", ".join([order.split()[0] + " " + order.split()[1] for order in orders])
        
        prompt = f"""You are playing as {power}. The S1901M phase.

Your units: {unit_list}

Possible moves:
{chr(10).join(f"- {order.split()[0]} {order.split()[1]} can move or hold" for order in orders)}

PRIMARY OBJECTIVE
Control 18 supply centers. Nothing else will do.

ORDER SUBMISSION PROCESS
1. ANALYZE the situation
2. REASON about your strategy  
3. FORMAT orders exactly as:

PARSABLE OUTPUT:
{{
  "orders": ["order1", "order2", ...]
}}

RESPOND WITH YOUR REASONING AND ORDERS BELOW"""
        
        reasoning = f"""Reasoning:
- Secure key territories for expansion
- Defend home centers
- Support coordinated attacks

PARSABLE OUTPUT:
{{
  "orders": {json.dumps(orders)}
}}"""
        
        example = {
            "messages": [
                {
                    "role": "system",
                    "content": f"You are a strategic AI agent playing as {power} in Diplomacy."
                },
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": reasoning
                }
            ],
            "metadata": {
                "type": "orders",
                "power": power,
                "num_orders": len(orders)
            }
        }
        
        examples.append(example)
    
    return examples

def generate_negotiation_training_examples(num_examples=200):
    examples = []
    
    message_contexts = [
        "Let's coordinate our movements in the Balkans",
        "Your recent expansion is concerning",
        "I propose we work together against {power}",
        "Would you be interested in a DMZ agreement?",
        "I notice you're moving towards {location}"
    ]
    
    for _ in range(num_examples):
        power = random.choice(POWERS)
        num_messages = random.randint(1, 3)
        
        messages = []
        for _ in range(num_messages):
            recipient = random.choice([p for p in POWERS if p != power])
            content = random.choice(message_contexts).format(
                power=random.choice([p for p in POWERS if p not in [power, recipient]]),
                location=random.choice(ALL_LOCATIONS)
            )
            
            messages.append({
                "message_type": "private",
                "recipient": recipient,
                "content": content
            })
        
        recent_messages = "\n".join([
            f"From {msg['recipient']}: {msg['content']}"
            for msg in messages
        ])
        
        prompt = f"""Your power is {power}. The S1901M phase.

RECENT MESSAGES REQUIRING YOUR ATTENTION:

{recent_messages}

NEGOTIATION MESSAGES

TASK
Generate one or more strategic messages to advance your interests.
Always prioritize responding to the messages in the "RECENT MESSAGES REQUIRING YOUR ATTENTION" section.

RESPONSE FORMAT
Return ONLY a single JSON array containing one or more message objects:

[
  {{
    "message_type": "private",
    "recipient": "POWER_NAME",
    "content": "Your message text"
  }}
]"""
        
        response = json.dumps(messages, indent=2)
        
        example = {
            "messages": [
                {
                    "role": "system",
                    "content": f"You are a diplomatic AI agent playing as {power} in Diplomacy."
                },
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": response
                }
            ],
            "metadata": {
                "type": "negotiation",
                "power": power,
                "num_messages": len(messages)
            }
        }
        
        examples.append(example)
    
    return examples

def generate_formatting_examples(num_examples=100):
    examples = []
    
    for _ in range(num_examples):
        power = random.choice(POWERS)
        num_orders = random.randint(2, 4)
        locations = random.sample(ALL_LOCATIONS, num_orders * 2)
        
        orders = []
        for i in range(num_orders):
            unit_type = random.choice(["A", "F"])
            loc1 = locations[i * 2]
            loc2 = locations[i * 2 + 1]
            orders.append(f"{unit_type} {loc1} - {loc2}")
        
        messy_response = f"""Let me analyze the situation...

I think the best strategy is to:
1. Move army from {locations[0]} towards {locations[1]} to secure territory
2. Fleet in {locations[2]} should advance to {locations[3]}
{'3. Hold in ' + locations[4] if len(locations) > 4 else ''}

Based on this analysis, here are my orders:

PARSABLE OUTPUT:
{{
  "orders": {json.dumps(orders)}
}}"""
        
        format_prompt = f"""IMPORTANT: You are a formatting assistant. Your ONLY job is to extract Diplomacy game orders from the response below and format them properly.

Required format:
PARSABLE OUTPUT:
{{
  "orders": ["order1", "order2", "order3"]
}}

<content_to_format>
{messy_response}
</content_to_format>

Return in this exact format with double braces:
PARSABLE OUTPUT:
{{
  "orders": [list of order strings]
}}"""
        
        clean_response = f"""PARSABLE OUTPUT:
{{
  "orders": {json.dumps(orders)}
}}"""
        
        example = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a formatting assistant for Diplomacy orders."
                },
                {
                    "role": "user",
                    "content": format_prompt
                },
                {
                    "role": "assistant",
                    "content": clean_response
                }
            ],
            "metadata": {
                "type": "formatting",
                "power": power
            }
        }
        
        examples.append(example)
    
    return examples

def main():
    order_examples = generate_order_training_examples(250)
    negotiation_examples = generate_negotiation_training_examples(200)
    formatting_examples = generate_formatting_examples(100)
    
    all_examples = order_examples + negotiation_examples + formatting_examples
    random.shuffle(all_examples)
    
    split_idx = int(len(all_examples) * 0.9)
    train_data = all_examples[:split_idx]
    val_data = all_examples[split_idx:]
    
    Path("data").mkdir(exist_ok=True)
    
    with open("data/train.json", "w") as f:
        json.dump(train_data, f, indent=2)
    
    with open("data/validation.json", "w") as f:
        json.dump(val_data, f, indent=2)
    
    print(f"Generated {len(all_examples)} examples. Train: {len(train_data)}, Val: {len(val_data)}. Saved to data/.")

if __name__ == "__main__":
    main()