# Uso de IA

## IA dentro del producto

| Campo | Valor |
| --- | --- |
| Proveedor | Groq (`AI_PROVIDER=groq`, SDK `groq`) |
| Tarea | Chat completions en modo JSON (`response_format={"type": "json_object"}`) |
| Modelo | `qwen/qwen3.8-27b` (configurable con `GROQ_MODEL`) |
| Uso | Clasificar cada mensaje en una de las tareas (correo, evento, WhatsApp u otra) y extraer en JSON sus campos (destinatario, asunto, fecha, hora, mensaje). El modelo sklearn también predice la tarea en cada mensaje; su predicción se registra para compararla con la del LLM |
| Modo por defecto | `mock` (regex local, la tarea la decide sklearn), obligatorio en tests/CI |
| Salvaguardas | Prompt que exige JSON y prohíbe inventar datos; validación de la tarea y de las claves; si el LLM falla decide sklearn y extrae el mock; el usuario siempre confirma antes de cualquier acción |

## IA como herramienta de desarrollo

| Herramienta | Para qué | Qué acepté / revisé |
| --- | --- | --- |
| Claude Code (Anthropic) | Ayuda con la estructura del proyecto (organización modular en `data`, `model`, `ai`, `assistant` y `api`) y con la conexión a Groq (cliente con el SDK `groq`, configuración de `GROQ_API_KEY`/`GROQ_MODEL` y elección del modelo) | Revisé la estructura propuesta y el cliente de Groq; probé la conexión con mi clave y ejecuté el pipeline y los tests localmente |

El EDA (`jupyter/eda_es.ipynb`) y el prototipo del modelo (`jupyter/modelo.ipynb`) son trabajo propio
y sirvieron de base para `model/train.py`.
