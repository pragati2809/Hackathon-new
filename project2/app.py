from __future__ import annotations
import os, io, textwrap
from dataclasses import dataclass, asdict
from typing import List, Optional

import streamlit as st
import concurrent.futures
from PIL import Image
import requests
import torch
from transformers import pipeline

# PDF Export
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import cm


# ----------------------------- Data Model ----------------------------- #
@dataclass
class Scene:
    index: int
    title: str
    text: str
    image_prompt: str
    image_bytes: Optional[bytes] = None
    extra_text: Optional[str] = None

    def to_dict(self):
        d = asdict(self)
        if self.image_bytes is not None:
            d["image_bytes"] = f"<{len(self.image_bytes)} bytes>"
        return d

# --------------------------- Story Writer ----------------------------- #
@st.cache_resource(show_spinner=False)
def load_story_writer():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text2text-generation", model="google/flan-t5-base", device=device)

story_writer = load_story_writer()

def generate_story_paragraph(scene: Scene) -> str:
    prompt = (
        f"Expand this into a short, vivid paragraph:\n\n"
        f"Title: {scene.title}\n"
        f"Description: {scene.text}\n\n"
        f"Paragraph:"
    )
    try:
        out = story_writer(
            prompt,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
        )
        text = out[0]["generated_text"].strip()
        if text.startswith(prompt):
            text = text[len(prompt):].strip()
        return text
    except Exception as e:
        st.exception(e)
        return "(Could not generate story.)"

# --------------------------- Scene Generator -------------------------- #
def generate_scenes_locally(idea, genre, tone, audience, n_scenes) -> List[Scene]:
    base_titles = ["Opening", "Rising Trouble", "Turning Point", "The Peak", "Aftermath"]
    titles = base_titles[:n_scenes]

    scenes: List[Scene] = []
    for i, t in enumerate(titles, start=1):
        paragraph = textwrap.fill(
            f"[{genre}/{tone}/{audience}] {t}: "
            f"Based on the idea — {idea} — the story moves forward here with vivid description.",
            width=100,
        )
        image_prompt = (
            f"{genre} {tone} illustration of {idea.lower()} — scene '{t}'. "
            "Wide shot, cinematic lighting, detailed environment, expressive characters."
        )
        scenes.append(Scene(i, t, paragraph, image_prompt))
    return scenes

# --------------------------- Hugging Face API -------------------------- #
HF_TOKEN = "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"
API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

def generate_image(image_prompt: str) -> Optional[bytes]:
    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json={"inputs": image_prompt}
        )
        if response.status_code == 200:
            return response.content
        else:
            print("Image generation failed:", response.status_code, response.text)
            return None
    except Exception as e:
        print("Image generation error:", e)
        return None


# ----------------------------- PDF Export ----------------------------- #
def export_pdf(scenes: List[Scene], title: str) -> Optional[bytes]:
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 2 * cm
    text_width = width - 2 * margin

    for sc in scenes:
        c.setFont("Helvetica-Bold", 16)
        c.drawString(margin, height - margin, f"{sc.index}. {sc.title}")
        c.setFont("Helvetica", 11)

        # Text block
        y = height - margin - 1.2 * cm
        wrapped = textwrap.wrap(sc.text, width=95)
        for line in wrapped:
            c.drawString(margin, y, line)
            y -= 14
            if y < margin + 8 * cm:
                break

        # Extra story text if available
        if sc.extra_text:
            wrapped_extra = textwrap.wrap(sc.extra_text, width=95)
            for line in wrapped_extra:
                c.drawString(margin, y, line)
                y -= 14
                if y < margin:
                    c.showPage()
                    y = height - margin
                    c.setFont("Helvetica", 11)

        # Image if available
        if sc.image_bytes:
            try:
                img = Image.open(io.BytesIO(sc.image_bytes))
                img_ratio = img.width / img.height
                max_w, max_h = text_width, 10 * cm
                if max_w / max_h > img_ratio:
                    draw_h = max_h
                    draw_w = draw_h * img_ratio
                else:
                    draw_w = max_w
                    draw_h = draw_w / img_ratio
                c.drawImage(
                    ImageReader(img),
                    margin,
                    margin,
                    width=draw_w,
                    height=draw_h,
                    preserveAspectRatio=True,
                    mask="auto",
                )
            except Exception:
                pass
        c.showPage()

    c.save()
    buf.seek(0)
    return buf.read()

# ------------------------------- UI Layer ------------------------------ #
st.set_page_config(page_title="Text-to-Image Story Generator", page_icon="📖", layout="wide")
st.title("📖 Text-to-Image Story Generator")

with st.sidebar:
    st.header("Settings")
    idea = st.text_area(
        "Give Your Story idea", 
        placeholder="A young girl finds a secret door in her grandmother's attic.",
        height=120,
    )
    colA, colB = st.columns(2)
    with colA:
        genre = st.selectbox("Genre", ["fantasy", "sci-fi", "mystery", "adventure", "comedy", "drama"])
        audience = st.selectbox("Audience", ["kids", "teens", "adults"])
    with colB:
        tone = st.selectbox("Tone", ["lighthearted", "whimsical", "epic", "dark", "hopeful", "poignant"])
        n_scenes = st.slider("# of scenes", 3, 5, value=4)

    art_style = st.selectbox("Art style", ["storybook watercolor", "cartoon", "anime", "realistic", "painterly", "3D render"])
    go = st.button("✨ Generate Story")

if "scenes" not in st.session_state:
    st.session_state["scenes"] = []

scenes: List[Scene] = st.session_state["scenes"]

def build_image_prompt(base: str, art_style: str) -> str:
    return base.rstrip(".") + f", style: {art_style}, high detail, cinematic lighting"

if go and idea.strip():
    scenes = generate_scenes_locally(idea.strip(), genre, tone, audience, n_scenes)
    for sc in scenes:
        sc.image_prompt = build_image_prompt(sc.image_prompt or sc.text, art_style)

    # Run all image generations in parallel
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(generate_image, sc.image_prompt): sc for sc in scenes}
        for future in concurrent.futures.as_completed(futures):
            sc = futures[future]
            try:
                sc.image_bytes = future.result()
            except Exception as e:
                print(f"Image generation failed for scene {sc.index}:", e)

    st.session_state.scenes = scenes

scenes = st.session_state.scenes
if scenes:
    st.subheader("Your Illustrated Story")

    for sc in scenes:
        with st.container(border=True):
            st.markdown(f"### Scene {sc.index}: {sc.title}")
            st.write(sc.text)

            cols = st.columns([3, 2])
            with cols[0]:
                st.caption("Image prompt (editable)")
                new_prompt = st.text_area(f"prompt_{sc.index}", value=sc.image_prompt, height=100, label_visibility="collapsed")
                if new_prompt != sc.image_prompt:
                    sc.image_prompt = new_prompt

                if st.button("🖼 Generate image", key=f"img_{sc.index}"):
                    sc.image_bytes = generate_image(sc.image_prompt)

                if st.button("✍ Expand Story", key=f"story_{sc.index}"):
                    sc.extra_text = generate_story_paragraph(sc)

            with cols[1]:
                if sc.image_bytes:
                    st.image(sc.image_bytes, caption=f"Scene {sc.index} — Illustration")
                else:
                    st.info("No image yet. Click Generate image above.")

            if sc.extra_text:
                st.markdown(f"*Extra Story:* {sc.extra_text}")

    # Export controls
    st.divider()
    if st.button("🧾 Export PDF"):
        pdf_bytes = export_pdf(scenes, title="Illustrated Story")
        if pdf_bytes:
            st.download_button(
                "📥 Download Story PDF",
                data=pdf_bytes,
                file_name="story.pdf",
                mime="application/pdf",
            )
else:
    st.info("Add a story idea and click Generate Story to begin.")
