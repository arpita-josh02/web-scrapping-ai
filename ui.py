import gradio as gr
from chatbot import load_qa, ask_question  # import functions from main.py

with gr.Blocks() as demo:
    gr.Markdown("## 🌐 Website Q&A Assistant (Ollama + LangChain)")

    with gr.Row():
        url_input = gr.Textbox(label="Enter Website URL", placeholder="https://example.com")
        init_button = gr.Button("🚀 Initialize")

    status_output = gr.Markdown("")

    with gr.Row():
        question_input = gr.Textbox(label="Ask a Question")
        ask_button = gr.Button("💬 Ask")

    answer_output = gr.Textbox(label="Answer", lines=5)
    sources_output = gr.Textbox(label="Source Documents", lines=5)

    init_button.click(fn=load_qa, inputs=[url_input], outputs=[status_output])
    ask_button.click(fn=ask_question, inputs=[url_input, question_input], outputs=[answer_output, sources_output])

demo.launch()
