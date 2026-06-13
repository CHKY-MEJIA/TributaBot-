from pydantic import BaseModel, Field

class RespuestaTributaria(BaseModel):
    respuesta: str = Field(
        description="Respuesta principal a la consulta tributaria en lenguaje claro"
    )
    fuente_normativa: str = Field(
        description="Artículos del ET, leyes o resoluciones DIAN que respaldan la respuesta"
    )
    disclaimer: str = Field(
        description="Aviso sobre la necesidad de consultar un contador certificado"
    )
