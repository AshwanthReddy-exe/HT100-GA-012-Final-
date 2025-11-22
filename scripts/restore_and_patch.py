import json
import os

notebook_path = '/home/spiderman/Desktop/hackthon/off.ipynb'

def restore_and_patch():
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    cells = nb['cells']
    
    # Define the correct source code for each function as a list of strings (lines)
    # Note: We need to be careful with newlines.
    
    blip_source = [
        "def blip_caption(images):\n",
        "    print(\"\\n[BLIP] Loading local model...\")\n",
        "    processor = BlipProcessor.from_pretrained(BLIP_MODEL)\n",
        "    model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL).to(device)\n",
        "\n",
        "    print(\"BLIP loaded on:\", next(model.parameters()).device)\n",
        "\n",
        "    caps = []\n",
        "    for i, img in enumerate(images):\n",
        "        inputs = processor(img, return_tensors=\"pt\").to(device)\n",
        "        with torch.no_grad():\n",
        "            out = model.generate(**inputs, max_new_tokens=40)\n",
        "        cap = processor.decode(out[0], skip_special_tokens=True)\n",
        "        caps.append(cap)\n",
        "        print(f\"Caption {i+1}: {cap}\")\n",
        "\n",
        "    # Cleanup memory\n",
        "    del model\n",
        "    del processor\n",
        "    import gc\n",
        "    gc.collect()\n",
        "    torch.cuda.empty_cache()\n",
        "\n",
        "    return caps\n",
        "\n",
        "\n",
        "def clip_embeddings(images):\n",
        "    print(\"\\n[CLIP] Loading local model...\")\n",
        "    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)\n",
        "    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)\n",
        "\n",
        "    print(\"CLIP loaded on:\", next(model.parameters()).device)\n",
        "\n",
        "    embs = []\n",
        "    for img in images:\n",
        "        inp = processor(images=img, return_tensors=\"pt\").to(device)\n",
        "        with torch.no_grad():\n",
        "            vec = model.get_image_features(**inp)[0].cpu().numpy()\n",
        "        vec /= (np.linalg.norm(vec) + 1e-9)\n",
        "        embs.append(vec)\n",
        "\n",
        "    # Cleanup memory\n",
        "    del model\n",
        "    del processor\n",
        "    import gc\n",
        "    gc.collect()\n",
        "    torch.cuda.empty_cache()\n",
        "\n",
        "    return np.stack(embs)\n",
        "\n",
        "\n"
    ]

    phi_source = [
        "def phi_story(prompt):\n",
        "    print(\"\\n[PHI] Loading local Phi model…\")\n",
        "\n",
        "    tok = AutoTokenizer.from_pretrained(PHI_MODEL)\n",
        "    model = AutoModelForCausalLM.from_pretrained(\n",
        "        PHI_MODEL,\n",
        "        torch_dtype=torch.float16 if device==\"cuda\" else torch.float32,\n",
        "        device_map=\"auto\"\n",
        "    )\n",
        "\n",
        "    print(\"Phi loaded on:\", next(model.parameters()).device)\n",
        "\n",
        "    inputs = tok(prompt, return_tensors=\"pt\").to(device)\n",
        "\n",
        "    with torch.no_grad():\n",
        "        out = model.generate(\n",
        "            **inputs,\n",
        "            max_new_tokens=400,\n",
        "            temperature=0.8,\n",
        "            top_p=0.9,\n",
        "            do_sample=True\n",
        "        )\n",
        "\n",
        "    story = tok.decode(out[0], skip_special_tokens=True)\n",
        "    story = story.replace(prompt, \"\").strip()\n",
        "\n",
        "    # Cleanup memory\n",
        "    del model\n",
        "    del tok\n",
        "    import gc\n",
        "    gc.collect()\n",
        "    torch.cuda.empty_cache()\n",
        "\n",
        "    return story\n"
    ]

    for cell in cells:
        if cell['cell_type'] == 'code':
            source = "".join(cell['source'])
            
            if "def blip_caption(images):" in source:
                print("Replacing blip_caption and clip_embeddings cell...")
                # This cell contains both blip_caption and clip_embeddings in the original file?
                # Let's check the original file structure.
                # In step 5:
                # Cell 2 (execution_count 2) has load_images, blip_caption, clip_embeddings.
                # Wait, load_images is also there.
                
                # I need to include load_images in the replacement or only replace the relevant parts.
                # Replacing the whole cell is safer if I have the whole content.
                # The cell starts with load_images.
                
                # Let's reconstruct the full cell content.
                load_images_source = [
                    "def load_images(folder):\n",
                    "    paths = []\n",
                    "    for f in sorted(os.listdir(folder)):\n",
                    "        if f.lower().endswith((\".jpg\",\".jpeg\",\".png\",\".webp\")):\n",
                    "            paths.append(os.path.join(folder, f))\n",
                    "    if not paths:\n",
                    "        raise ValueError(\"No images found in folder:\", folder)\n",
                    "\n",
                    "    imgs = [Image.open(p).convert(\"RGB\") for p in paths]\n",
                    "    return paths, imgs\n",
                    "\n",
                    "\n"
                ]
                
                full_cell_source = load_images_source + blip_source
                cell['source'] = full_cell_source
                
            elif "def phi_story(prompt):" in source:
                print("Replacing phi_story cell...")
                cell['source'] = phi_source

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    
    print("Notebook restored and patched successfully.")

if __name__ == "__main__":
    restore_and_patch()
