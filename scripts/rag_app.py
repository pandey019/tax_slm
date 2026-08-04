"""Launch the RAG Q&A interface: retrieval + your model as reader."""
import gradio as gr

from taxslm.rag import RAG

print("loading RAG (bge retriever + your model as reader)...")
rag = RAG()
print("ready.")


def ask(question, k):
    if not question.strip():
        return "Ask a question first.", ""
    result = rag.ask(question, k=int(k))
    model_out = ("**Your model's continuation** (base model, grounded on retrieved law):\n\n> "
                 + result["continuation"].replace("\n", " "))
    sources = "### Retrieved real law (accurate, citable)\n\n" + "\n\n".join(
        f"**[{i+1}]** (match {p.score:.2f}) - {p.source}\n\n{p.text[:400]}..."
        for i, p in enumerate(result["passages"]))
    return model_out, sources


DESCRIPTION = """
# Indian Legal RAG - powered by a from-scratch model

Retrieves the real statute/case-law text for your question, then our own
`indian-tax-law-slm-base` model continues it in legal register.
Sources on the right are the accurate, citable law. *Not legal advice.*
"""

with gr.Blocks(title="Indian Legal RAG") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            q = gr.Textbox(label="Your question", lines=2,
                           placeholder="e.g. deduction under section 80C")
            k = gr.Slider(2, 8, value=4, step=1, label="Passages to retrieve")
            btn = gr.Button("Ask", variant="primary")
            model_out = gr.Markdown()
        with gr.Column():
            sources = gr.Markdown()
    btn.click(ask, [q, k], [model_out, sources])
    gr.Examples(["deduction under section 80C", "who is an assessee",
                 "due date for filing return", "penalty for late filing"], inputs=q)

if __name__ == "__main__":
    demo.launch()
