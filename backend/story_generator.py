import os
import glob
import re
import math
import time
import textwrap
from typing import List, Dict, Optional

import torch
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    CLIPProcessor, CLIPModel,
    AutoTokenizer, AutoModelForCausalLM
)

# -----------------------------
# CONFIG
# -----------------------------
# Determine the project root directory (one level up from this file)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = {
    "IMAGE_FOLDER": os.path.join(BASE_DIR, "img"),
    "BLIP_MODEL": os.path.join(BASE_DIR, "models", "blip"),
    "CLIP_MODEL": os.path.join(BASE_DIR, "models", "clip"),
    "STORY_LLM": os.path.join(BASE_DIR, "models", "llama"),
    "CAPTION_MIN_WORDS": 5,
    # generation controls
    "STORY_TEMPERATURE": 0.85,
    "STORY_TOP_P": 0.92,
    "STORY_REPETITION_PENALTY": 1.08,
    "NO_REPEAT_NGRAM_SIZE": 4,
    "MAX_TOKENS_HARD_LIMIT": 2000,
    "TITLE_MAX_TOKENS": 30
}

# -----------------------------
# DEVICE selection
# -----------------------------
if torch.backends.mps.is_available():
    DEVICE_STR = "mps"
elif torch.cuda.is_available():
    DEVICE_STR = "cuda"
else:
    DEVICE_STR = "cpu"
print("Device:", DEVICE_STR)

TORCH_DEVICE = torch.device("cuda" if DEVICE_STR == "cuda" else "cpu")

# -----------------------------
# Global Models
# -----------------------------
blip_processor = None
blip_model = None
clip_processor = None
clip_model = None
story_tokenizer = None
story_model = None

def load_models():
    global blip_processor, blip_model, clip_processor, clip_model, story_tokenizer, story_model
    
    print("Loading BLIP caption model...")
    blip_processor = BlipProcessor.from_pretrained(CONFIG["BLIP_MODEL"])
    blip_dtype = torch.float32 if DEVICE_STR in ("mps", "cpu") else torch.float16
    blip_model = BlipForConditionalGeneration.from_pretrained(CONFIG["BLIP_MODEL"], torch_dtype=blip_dtype)
    try:
        blip_model = blip_model.to(DEVICE_STR)
    except Exception:
        blip_model = blip_model.to(TORCH_DEVICE)

    print("Loading CLIP model...")
    clip_processor = CLIPProcessor.from_pretrained(CONFIG["CLIP_MODEL"])
    clip_model = CLIPModel.from_pretrained(CONFIG["CLIP_MODEL"])
    try:
        clip_model = clip_model.to(DEVICE_STR)
    except Exception:
        clip_model = clip_model.to(TORCH_DEVICE)
    clip_model.eval()

    print("Loading story LLM tokenizer & model:", CONFIG["STORY_LLM"])
    story_tokenizer = AutoTokenizer.from_pretrained(CONFIG["STORY_LLM"])
    story_dtype = torch.float16 if DEVICE_STR == "cuda" else torch.float32
    story_model = AutoModelForCausalLM.from_pretrained(
        CONFIG["STORY_LLM"],
        torch_dtype=story_dtype,
        device_map="auto"
    )

# -----------------------------
# Utility helpers
# -----------------------------
_sentence_split_re = re.compile(r'(?<=[.!?])\s+')

def split_into_sentences(text: str) -> List[str]:
    """Simple sentence split keeping punctuation on sentences."""
    if not text:
        return []
    parts = _sentence_split_re.split(text.strip())
    return [p.strip() for p in parts if p.strip()]

def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))

def clean_redundant_paragraphs(story: str) -> str:
    """Remove identical repeated paragraphs while preserving order."""
    paragraphs = [p.strip() for p in story.split("\n") if p.strip()]
    seen = set()
    out = []
    for p in paragraphs:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return "\n\n".join(out)

# -----------------------------
# Captioning (BLIP)
# -----------------------------
def generate_caption(image_path: str, min_words: Optional[int] = None) -> str:
    img = Image.open(image_path).convert("RGB")
    inputs = blip_processor(images=img, return_tensors="pt").to(story_model.device)
    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=40)
    caption = blip_processor.decode(out[0], skip_special_tokens=True).strip()
    minw = CONFIG["CAPTION_MIN_WORDS"] if min_words is None else min_words
    if word_count(caption) < minw:
        fname = os.path.basename(image_path).rsplit(".", 1)[0].replace("_", " ")
        caption = (caption + " " + fname + " showing a person, medium shot.").strip()
    return caption

# -----------------------------
# CLIP embeddings & KMeans Clustering
# -----------------------------
def compute_clip_image_embeddings(image_paths: List[str]) -> np.ndarray:
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = clip_processor(images=imgs, return_tensors="pt").to(story_model.device)
    with torch.no_grad():
        emb = clip_model.get_image_features(**inputs)
    emb = emb.detach().cpu().numpy()
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    return emb

def cluster_images(embeddings: np.ndarray, captions: List[str]):
    n = len(embeddings)
    k = min(3, n)

    if n == 1:
        return [0], "Cluster 1: " + captions[0]

    kmeans = KMeans(n_clusters=k, random_state=42).fit(embeddings)
    labels = kmeans.labels_

    cluster_map = {}
    for i, c in enumerate(labels):
        cluster_map.setdefault(c, []).append(captions[i])

    insight = " ; ".join(
        [f"Cluster {c+1}: " + " | ".join(caps[:2]) for c, caps in cluster_map.items()]
    )
    
    return labels.tolist(), insight

# -----------------------------
# Prompt builder
# -----------------------------
def build_prompt(captions: List[str], insight: str, genre: str = "fairy_tale", tone: str = "warm", desired_words: int = 800) -> str:
    prompt = f"""
You are a creative storyteller. Convert the ordered image captions into one coherent story.
Maintain consistent tone ({tone}) and flow. Style: {genre}.
Target length: around {desired_words} words.

Image Captions (in order):
"""
    for i, c in enumerate(captions, 1):
        prompt += f"{i}. {c}\n"

    prompt += f"\nCLIP Thematic Clusters:\n{insight}\n\n"
    prompt += "Final Story:\n"
    return prompt

# -----------------------------
# Title generation
# -----------------------------
def generate_title(story_text: str) -> str:
    prompt = f"Generate a creative, concise title (one short phrase) for the story below:\n\n{story_text}\n\nTitle:"
    inputs = story_tokenizer(prompt, return_tensors="pt").to(story_model.device)
    with torch.no_grad():
        out = story_model.generate(
            **inputs,
            max_new_tokens=CONFIG["TITLE_MAX_TOKENS"],
            temperature=0.6,
            top_p=0.9,
            do_sample=False,
            no_repeat_ngram_size=2
        )
    raw = story_tokenizer.decode(out[0], skip_special_tokens=True)
    if "Title:" in raw:
        title = raw.split("Title:", 1)[-1].strip().splitlines()[0].strip()
    else:
        title = raw.strip().splitlines()[0].strip()
    return title

# -----------------------------
# Core pipeline
# -----------------------------
def generate_story_for_images(image_paths: List[str], genre: str = "fairy_tale", tone: str = "warm",
                              desired_words: int = 800) -> Dict:
    """
    Full pipeline:
    - captions
    - CLIP embeddings
    - KMeans clustering -> insight
    - build prompt & generate story
    - generate title
    """
    # 1) captions
    captions = []
    for p in image_paths:
        c = generate_caption(p)
        captions.append(c)

    # 2) embeddings & clustering
    emb = compute_clip_image_embeddings(image_paths) if len(image_paths) > 0 else np.zeros((0, 512))
    labels, insight = cluster_images(emb, captions) if emb.shape[0] > 0 else ([], "")

    # 3) build prompt
    prompt = build_prompt(captions, insight, genre=genre, tone=tone, desired_words=desired_words)

    # 4) generation
    # Estimate tokens roughly
    est_tokens = min(int(desired_words * 1.5) + 100, CONFIG["MAX_TOKENS_HARD_LIMIT"])
    
    inputs = story_tokenizer(prompt, return_tensors="pt").to(story_model.device)
    with torch.no_grad():
        out = story_model.generate(
            **inputs,
            max_new_tokens=est_tokens,
            temperature=CONFIG["STORY_TEMPERATURE"],
            top_p=CONFIG["STORY_TOP_P"],
            do_sample=True,
            no_repeat_ngram_size=CONFIG["NO_REPEAT_NGRAM_SIZE"],
            repetition_penalty=CONFIG["STORY_REPETITION_PENALTY"]
        )
    
    story = story_tokenizer.decode(out[0], skip_special_tokens=True)
    story = story.replace(prompt, "").strip()

    # 5) clean repeated paragraphs
    story = clean_redundant_paragraphs(story)

    # 6) title generation
    title = generate_title(story)

    # return structure
    return {
        "title": title,
        "story": story,
        "captions": captions,
        "cluster_insight": insight,
        "word_count": word_count(story)
    }
