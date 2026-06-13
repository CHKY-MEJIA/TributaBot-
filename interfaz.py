import gradio as gr
from agente import agent_executor

def responder(mensaje):
    try:
        resultado = agent_executor.invoke({
            "input": mensaje,
            "chat_history": ""
        })
        return resultado["output"]
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.Interface(
    fn=responder,
    inputs=gr.Textbox(placeholder="Tu consulta tributaria...", label="Consulta", lines=2),
    outputs=gr.Textbox(label="TributaBot responde", lines=10),
    title="TributaBot Colombia",
    description="Consultas tributarias - ET - DIAN - Ley 2277/2022. Herramienta informativa.",
    examples=[
        ["Cuanto vale la UVT en 2025?"],
        ["Quienes no estan obligados a declarar renta?"],
        ["Mi NIT termina en 47, cuando declaro renta?"],
        ["Cual es la tarifa del IVA en Colombia?"],
    ]
)

demo.launch(share=True)
