# Uso de IA

## IA dentro del producto

| Campo | Valor |
| --- | --- |
| Proveedor | Groq (`AI_PROVIDER=groq`, SDK `groq`) |
| Tarea | Chat completions en modo JSON (`response_format={"type": "json_object"}`) |
| Modelo | `qwen/qwen3.8-27b` (configurable con `GROQ_MODEL`) |
| Uso | Clasificar cada mensaje en una de las tareas (correo, evento, WhatsApp u otra) y extraer en JSON sus campos (destinatario, asunto, fecha, hora, mensaje). El modelo sklearn también predice la tarea en cada mensaje; su predicción se registra para compararla con la del LLM |
| Modo por defecto | `mock` (regex local, la tarea la decide sklearn), obligatorio en tests/CI |
| Salvaguardas | Prompt que exige JSON y prohíbe inventar datos; validación de la tarea y de las claves; si el LLM falla decide sklearn y extrae el mock; los campos se validan y normalizan en código; el usuario siempre revisa y confirma antes de ejecutar; timeout de 10 s y límite de peticiones por cliente |
| Monitorización | El dashboard muestra la latencia, el % de fallback a sklearn y el % de discrepancias sklearn ↔ LLM; `my-assistant evaluate --with-ai` mide también el F1 del LLM con el test fuera de distribución (Groq: F1 macro 0.980 frente a 0.514 de sklearn) |

## IA como herramienta de desarrollo

| Herramienta | Para qué | Qué acepté / revisé |
| --- | --- | --- |
| Claude Code (Anthropic) | Ayuda con la estructura del proyecto (organización modular en `data`, `model`, `ai`, `assistant` y `api`) y con la conexión a Groq (cliente con el SDK `groq`, configuración de `GROQ_API_KEY`/`GROQ_MODEL` y elección del modelo) | Revisé la estructura propuesta y el cliente de Groq; probé la conexión con mi clave y ejecuté el pipeline y los tests localmente |
| Claude Code (Anthropic) — Proyecto III | Planificación en 5 días; script de descarga de MASSIVE con checksum; persistencia SQLite; validación y normalización de campos (fechas, horas, teléfonos, agenda); ejecutores (SMTP, `.ics`, Google Calendar, `wa.me`); endpoints y dashboard de monitorización; Dockerfile, `render.yaml` y jobs de CI; evaluación fuera de distribución, `retrain` y límite de peticiones | Definí qué debía hacer cada día y las restricciones (nunca enviar correos reales en pruebas ni en Render, nada de datos personales en el repo, commits pequeños). Revisé cada cambio, probé el chat y el dashboard en el navegador, construí y arranqué la imagen Docker y comprobé el CI en verde. Del test de `data/real/`, 100 frases las escribí yo a mano (`author=RA`) y 200 las generé con ChatGPT con un prompt propio y las revisé (`author=chatgpt`) |
| ChatGPT (OpenAI) | Generar 200 de las 300 frases del test fuera de distribución (`data/real/real_test.csv`) | Revisé etiquetas y duplicados; comprobé que ninguna frase está en el dataset de entrenamiento; solo se usa para evaluar |

El EDA (`jupyter/eda_es.ipynb`) y el prototipo del modelo (`jupyter/modelo.ipynb`) son trabajo propio
y sirvieron de base para `model/train.py`.
