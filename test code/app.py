# app.py
import os
import io
import json
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import torch
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer,
    AutoModelForSeq2SeqLM, AutoTokenizer,
    GPT2Tokenizer
)
from PIL import Image
import pytesseract

# For translation between languages, we'll use MarianMT models from Hugging Face
from transformers import MarianMTModel, MarianTokenizer

# --------- Configuration ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Local model directories (these must exist and contain the saved models)
LOCAL_MODELS = {
    "t5": os.path.join(BASE_DIR, "t5-drug-qa-local"),
    "flan-t5": os.path.join(BASE_DIR, "flan-t5-drug-qa-local")
}

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Allowed upload types
ALLOWED_EXT = {"png", "jpg", "jpeg", "gif"}

# --------- Flask App ----------
app = Flask(__name__, template_folder="templates")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

# --------- Caching loaded models/tokenizers to avoid reloading ----------
loaded_models = {}
loaded_tokenizers = {}
translation_cache = {}  # cache translation models by pair id

# --------- Utility Helpers ----------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def load_generation_model(model_key):
    """Load (or return cached) model and tokenizer for generation"""
    if model_key in loaded_models:
        return loaded_models[model_key], loaded_tokenizers[model_key]

    model_path = LOCAL_MODELS.get(model_key)
    if model_path is None or not os.path.exists(model_path):
        raise FileNotFoundError(f"Local model path for '{model_key}' not found: {model_path}")

    # T5/FLAN-T5 can be loaded via Auto classes or specific T5 classes
    if model_key == "t5":
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
    elif model_key == "flan-t5":
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    else:
        raise ValueError("Unsupported model_key")

    model.to(device)
    model.eval()

    loaded_models[model_key] = model
    loaded_tokenizers[model_key] = tokenizer
    return model, tokenizer

def ocr_image(image_stream):
    """Extract text from uploaded image (PIL Image stream)."""
    image = Image.open(image_stream).convert("RGB")
    text = pytesseract.image_to_string(image, lang='eng+fra+ara')  # try multiple langs if installed
    text = text.strip()
    return text

def load_translation_models(src_lang, tgt_lang):
    """Return Marian model/tokenizer for a src→tgt translation pair. Caches models."""
    pair = f"{src_lang}-{tgt_lang}"
    if pair in translation_cache:
        return translation_cache[pair]

    # Using Helsinki-NLP/opus-mt models; model names vary by pair.
    # We'll try a couple of commonly available naming schemes (Helsinki).
    hf_model_name = None

    # mapping for a few languages we need: english (en), french (fr), arabic (ar)
    mapping = {
        ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
        ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
        ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
        ("en", "ar"): "Helsinki-NLP/opus-mt-en-ar",
        ("fr", "ar"): "Helsinki-NLP/opus-mt-fr-ar",
        ("ar", "fr"): "Helsinki-NLP/opus-mt-ar-fr",
    }
    if (src_lang, tgt_lang) in mapping:
        hf_model_name = mapping[(src_lang, tgt_lang)]
    else:
        # fallback to en->fr or fr->en if unknown
        hf_model_name = mapping.get((src_lang, tgt_lang), "Helsinki-NLP/opus-mt-en-fr")

    tokenizer = MarianTokenizer.from_pretrained(hf_model_name)
    model = MarianMTModel.from_pretrained(hf_model_name).to(device)
    translation_cache[pair] = (model, tokenizer)
    return model, tokenizer

def translate_text(text, src_lang, tgt_lang):
    """Translate text src_lang -> tgt_lang using MarianMT.
       src_lang and tgt_lang are: 'en', 'fr', 'ar'"""
    if src_lang == tgt_lang:
        return text
    model, tokenizer = load_translation_models(src_lang, tgt_lang)
    batch = tokenizer.prepare_seq2seq_batch([text], return_tensors="pt").to(device)
    with torch.no_grad():
        translated = model.generate(**batch, max_length=512)
    out = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
    return out

def generate_answer(model_key, question_en, prompt=""):
    """Generate answer in English using the chosen model."""
    model, tokenizer = load_generation_model(model_key)

    # Build a generation input. We keep it simple: inject prompt then question.
    if prompt:
        input_text = f"Tone: {prompt} | {question_en}"
    else:
        input_text = question_en

    # For t5/flan-t5 we feed input and generate
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=150, num_beams=4, early_stopping=True)
    # decode first sequence
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# --------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expected form fields:
      - model_key: "t5" or "flan-t5"
      - input_lang: 'en'|'fr'|'ar'   (language of question input)
      - output_lang: 'en'|'fr'|'ar'  (language of desired answer)
      - question: string (optional if image used)
      - prompt: optional instruction for tone/style
      - file: optional image
    """
    try:
        model_key = request.form.get("model_key", "flan-t5")
        input_lang = request.form.get("input_lang", "en")
        output_lang = request.form.get("output_lang", "en")
        question = request.form.get("question", "").strip()
        prompt = request.form.get("prompt", "").strip()

        # If an image was uploaded -> do OCR and try to get drug name
        ocr_text = ""
        if "file" in request.files:
            file = request.files["file"]
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(path)
                with open(path, "rb") as f:
                    ocr_text = ocr_image(f)
                # Optionally: remove file after OCR
                try:
                    os.remove(path)
                except Exception:
                    pass

        # Build a canonical English question:
        # If OCR provided a drug name, and user provided a question like "give me dosage for this",
        # replace "this" with the OCR drug name, otherwise append OCR info to question.
        if ocr_text:
            # If question is empty, assume user wants a general info about drug name
            if not question:
                question = f"What is {ocr_text} used for?"
            else:
                # replace "this" or "it" with the OCR text, else append
                q_lower = question.lower()
                if "this" in q_lower or "it" in q_lower:
                    # naive replacement
                    question = question.replace("this", ocr_text).replace("This", ocr_text).replace("it", ocr_text)
                else:
                    question = f"{question} Drug: {ocr_text}"

        # Translate incoming question to English (if required)
        if question:
            if input_lang != "en":
                try:
                    question_en = translate_text(question, input_lang, "en")
                except Exception as e:
                    # fallback: use original if translation fails
                    question_en = question
            else:
                question_en = question
        else:
            return jsonify({"error": "No question provided"}), 400

        # Generate answer in English
        answer_en = generate_answer(model_key, question_en, prompt=prompt)

        # Translate answer to the desired output language
        if output_lang != "en":
            try:
                answer_out = translate_text(answer_en, "en", output_lang)
            except Exception:
                answer_out = answer_en
        else:
            answer_out = answer_en

        return jsonify({
            "question_en": question_en,
            "answer_en": answer_en,
            "answer": answer_out,
            "ocr_text": ocr_text
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Serve static saved figure if needed
@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    # If you use Tesseract installed in non-standard path, set pytesseract.pytesseract.tesseract_cmd
    # For example on Windows:
    # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    app.run(host="0.0.0.0", port=5000, debug=True)
