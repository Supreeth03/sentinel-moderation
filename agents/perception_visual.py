"""
Perception Agent - Visual half. Describes video frames using LLaVA via transformers.
"""
import os
from paths import MODELS
import time
import torch
from PIL import Image
from transformers import LlavaForConditionalGeneration, AutoProcessor

MODEL_PATH = f"{MODELS}/vision/llava-7b"

print("Loading LLaVA...")
_processor = AutoProcessor.from_pretrained(MODEL_PATH)
_model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="cuda",
)
print("LLaVA loaded!")


def describe_image(image_path: str, prompt: str = "Describe what is happening in this image in detail, including people, actions, objects, and any concerning content.") -> dict:
    """Describe a single image using LLaVA."""
    image = Image.open(image_path).convert("RGB")
    conversation = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]},
    ]
    full_prompt = _processor.apply_chat_template(conversation, add_generation_prompt=True)

    inputs = _processor(images=image, text=full_prompt, return_tensors="pt").to("cuda", torch.float16)

    t0 = time.time()
    with torch.no_grad():
        output = _model.generate(**inputs, max_new_tokens=200, do_sample=False)
    elapsed = time.time() - t0

    response = _processor.decode(output[0], skip_special_tokens=True)
    # Extract just the assistant's response after the prompt
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()

    return {
        "description": response,
        "latency_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    import sys, json
    img = sys.argv[1] if len(sys.argv) > 1 else None
    if img:
        out = describe_image(img)
        print(json.dumps(out, indent=2))
    else:
        print("LLaVA ready! Pass an image path to test.")
