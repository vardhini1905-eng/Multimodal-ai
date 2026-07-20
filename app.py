import os
import tempfile
import gradio as gr
from google import genai
from gtts import gTTS

# ====================================
# Gemini Client
# ====================================
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ====================================
# Extract Text
# ====================================
def extract_text(file):
    if file is None:
        return "Please upload a file first.", None

    uploaded_file = client.files.upload(file=file.name)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            uploaded_file,
            "Extract all text exactly as written."
        ]
    )

    return response.text, None


# ====================================
# Summarize Document
# ====================================
def summarize(file):
    if file is None:
        return "Please upload a file first.", None

    uploaded_file = client.files.upload(file=file.name)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            uploaded_file,
            "Summarize this document in simple language."
        ]
    )

    return response.text, None


# ====================================
# Document Question Answering
# ====================================
def answer_question(file, question):

    if file is None:
        return "Please upload a file first.", None

    if not question.strip():
        return "Please enter a question.", None

    uploaded_file = client.files.upload(file=file.name)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            uploaded_file,
            f"""
Answer ONLY using the uploaded document.

Question:
{question}
"""
        ]
    )

    return response.text, None


# ====================================
# Audio Summary
# ====================================
def audio_summary(file):

    if file is None:
        return "Please upload a file first.", None

    uploaded_file = client.files.upload(file=file.name)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            uploaded_file,
            "Summarize this document."
        ]
    )

    summary = response.text

    audio_path = tempfile.NamedTemporaryFile(
        suffix=".mp3",
        delete=False
    ).name

    gTTS(summary).save(audio_path)

    return summary, audio_path


# ====================================
# Gradio Interface
# ====================================
with gr.Blocks(title="Gemini Document Analyzer") as demo:

    gr.Markdown("# 📄 Gemini Document Analyzer")

    with gr.Row():

        with gr.Column(scale=1):
            file = gr.File(
                label="Upload PDF or Image"
            )

        with gr.Column(scale=2):

            gr.Markdown("### 🛠️ Choose an Action")

            with gr.Row():
                btn_extract = gr.Button("🔍 Extract Text")
                btn_summary = gr.Button("📝 Summarize")
                btn_audio = gr.Button("🔊 Audio Summary")

            gr.Markdown("---")

            gr.Markdown("### ❓ Ask Questions")

            question = gr.Textbox(
                label="Question",
                placeholder="Ask anything about the uploaded document..."
            )

            btn_qa = gr.Button("💡 Answer Question", variant="primary")

    gr.Markdown("---")

    with gr.Row():

        output = gr.Textbox(
            label="Output",
            lines=12,
            scale=2
        )

        audio = gr.Audio(
            label="Generated Audio",
            scale=1
        )

    btn_extract.click(
        extract_text,
        inputs=file,
        outputs=[output, audio]
    )

    btn_summary.click(
        summarize,
        inputs=file,
        outputs=[output, audio]
    )

    btn_audio.click(
        audio_summary,
        inputs=file,
        outputs=[output, audio]
    )

    btn_qa.click(
        answer_question,
        inputs=[file, question],
        outputs=[output, audio]
    )

demo.launch(debug=True)
