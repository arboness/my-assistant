# My Assistant

Asistente personal de IA en español al que se le habla desde el navegador. Por ahora entiende
**tres tareas**:

| Tarea | Ejemplo |
| --- | --- |
| ✉️ Enviar correo | «envía un correo a laura sobre la reunión diciendo que se retrasa» |
| 📅 Añadir evento al calendario | «añade al calendario dentista mañana a las cinco» |
| 💬 Mandar WhatsApp | «manda un whatsapp a mamá diciendo que llego tarde» |

El asistente identifica la tarea, extrae y valida los datos (destinatario, asunto, fecha…) y
muestra una **tarjeta editable** con botones **Confirmar / Cancelar**. **Nada se ejecuta sin
confirmación**; al confirmar, el correo se envía por SMTP y el evento y el WhatsApp se preparan como
enlaces listos para abrir (Google Calendar / `.ics` y `wa.me`).

```text
                         ┌─► sklearn: predice la tarea (siempre, queda registrada)
navegador ──► /api/chat ─┤
                         └─► borde IA ─┬─ Groq: CLASIFICA la tarea + extrae campos ────┐
                                       └─ mock / fallo: tarea de sklearn + regex ──────┴─► propuesta
                                                                                            │
navegador ◄── /api/confirm ◄── ejecutor (SMTP · .ics · wa.me) ◄── usuario confirma ◄────────┘
```

## Entrega (Proyecto III)

| | |
| --- | --- |
| Repositorio | <https://github.com/arboness/my-assistant> (rama `master`) |
| Despliegue | <https://my-assistant-gcxk.onrender.com> — chat en `/`, dashboard en [`/dashboard`](https://my-assistant-gcxk.onrender.com/dashboard) (pide `ADMIN_TOKEN`), API en [`/docs`](https://my-assistant-gcxk.onrender.com/docs). Siempre despierto gracias a un ping cada 10 min (sección 9) |
| Arranque local | `uv sync`, `uv run my-assistant serve` → <http://127.0.0.1:8000> y <http://127.0.0.1:8000/dashboard> |
| Con Docker | `docker compose up --build` |
| Entrenar / inferir | `download → prepare → train → evaluate` y `predict "…"` (sección 4) |
| Evidencias | CI en verde en *Actions* (lint, tests, pipeline desde cero, imagen Docker); el dashboard lee `/api/metrics`, `/api/interactions`, `/api/actions` y `/api/logs` del backend real |
| Uso de IA | [`AI_USAGE.md`](AI_USAGE.md) |
| Presentación | [`docs/presentacion.pdf`](docs/presentacion.pdf) |

Este repositorio es el mismo del Proyecto II, como pide el enunciado. El del Proyecto I
(`dsia-26-27-arbones-rodrigo`) era el EDA inicial y no se reutiliza.

Pipeline E2E: **ingesta** (`download`, checksum) → **procesamiento** (`prepare`) → **modelo**
(sklearn + Groq) → **API** (FastAPI, SQLite) → **dashboard** (`/dashboard`) → **despliegue**
(Docker + Render, CI).

![Flujo de un mensaje](docs/flujo_mensaje.png)

Otros diagramas en [`docs/`](docs/): el de arquitectura recoge además la visión de futuro (más canales y proveedores).

## 1. Dominio y datos

- **Dominio:** asistentes conversacionales / comprensión del lenguaje natural (NLU) en español.
- **Motivación:** clasificar órdenes de voz/texto en acciones concretas es el primer paso de
  cualquier asistente; el producto final (Proyecto III) ejecutará esas acciones con confirmación.
- **Dataset:** [Amazon MASSIVE](https://github.com/alexa/massive) (locale `es-ES`), 16 521 frases
  etiquetadas con 60 intenciones. **Licencia CC BY 4.0.**
  Cita: FitzGerald et al., *MASSIVE: A 1M-Example Multilingual Natural Language Understanding
  Dataset with 51 Typologically-Diverse Languages*, 2022.
- **Mapeo de etiquetas** (`src/my_assistant/data/dataset.py`):

  | MASSIVE | Asistente |
  | --- | --- |
  | `email_sendemail` | `send_email` |
  | `calendar_set` | `create_event` |
  | frases que mencionan WhatsApp | `send_whatsapp` |
  | resto (59 intenciones) | `other` |

- **Datos sintéticos:** MASSIVE no tiene intención de mensajería instantánea, así que se generan
  600 frases de WhatsApp con plantillas (semilla 42, reparto 70/15/15). Es una limitación conocida:
  por eso el III añade un test set fuera de distribución y reentrena con las frases que los usuarios
  confirman en la app (sección 5).

**Los datos no se versionan.** `my-assistant download` baja el tarball oficial de MASSIVE 1.1
(`amazon-massive-nlu-dataset.s3.amazonaws.com`, ~40 MB), extrae solo `es-ES.jsonl` en `data/raw/`
y comprueba su SHA-256 (`310462a7…c4a5`). Si el fichero ya está y es correcto, no descarga nada.
El notebook de EDA genera `data/clean/es-ES.jsonl`, que tampoco se versiona.

- **Test set fuera de distribución** (`data/real/real_test.csv`): 300 frases independientes de las
  plantillas: 100 de WhatsApp escritas por mí a mano (`author=RA`) y 200 generadas con ChatGPT a partir
  de un prompt propio (`author=chatgpt`), con las grafías reales de WhatsApp (was, wass, wsp, wasap,
  whats, guasap…) y casos difíciles. Solo se usa para evaluar; ver [`data/real/README.md`](data/real/README.md).

## 2. Estructura

```text
my-assistant/
├── data/
│   ├── raw/              # MASSIVE es-ES (descargado con `download`, no versionado)
│   ├── clean/            # salida del notebook de EDA (no versionado)
│   ├── processed/        # dataset del asistente (generado por `prepare`, no versionado)
│   ├── real/             # test set fuera de distribución (versionado)
│   └── app/              # assistant.db: SQLite de la app (no versionado)
├── jupyter/              # EDA y prototipo del modelo
├── models/               # intent_classifier.joblib (versionado, ~2 MB)
├── reports/              # metrics.json generado por `train`
├── logs/                 # logs rotativos (no versionado)
├── src/my_assistant/
│   ├── config.py         # settings desde .env
│   ├── logging_conf.py
│   ├── labels.py         # etiquetas y mapeo MASSIVE -> asistente
│   ├── cli.py            # download | prepare | train | predict | serve
│   ├── data/download.py  # descarga de MASSIVE con verificación SHA-256
│   ├── data/dataset.py   # carga, limpieza, mapeo y datos sintéticos
│   ├── model/train.py    # TF-IDF + LogisticRegression, selección de C, métricas
│   ├── model/predict.py  # carga joblib + inferencia con umbral de confianza
│   ├── ai/client.py      # borde IA tipado: Mock / Groq / Fallback
│   ├── assistant/service.py  # orquestación + acciones pendientes de confirmar
│   ├── assistant/fields.py   # validación de fechas, horas, emails y teléfonos
│   ├── contacts.py           # agenda de contactos
│   ├── executors.py          # ejecución: SMTP, .ics + Google Calendar, wa.me
│   ├── storage/repository.py # SQLite: interacciones, acciones y métricas agregadas
│   └── api/              # FastAPI + chat (static/index.html) + dashboard (static/dashboard.html)
├── tests/                # pytest (unitarios + integración marcada)
├── Dockerfile · docker-compose.yml · render.yaml   # empaquetado y despliegue
└── .github/workflows/    # CI (GitHub Actions)
```

El núcleo (`data`, `model`, `ai`, `assistant`, `storage`, `executors`) no depende de la web: la API es una capa fina
que se puede sustituir o ampliar en el III sin reescribir nada.

## 3. Instalación

```powershell
uv sync                     # o: pip install -r requirements.txt && pip install -e .
copy .env.example .env      # AI_PROVIDER=mock por defecto
```

## 4. Pipeline

```powershell
uv run my-assistant download                # MASSIVE es-ES -> data/raw/ (verifica SHA-256)
uv run my-assistant prepare                 # raw -> data/processed/assistant_dataset.csv
uv run my-assistant train                   # entrena, guarda models/ y reports/metrics.json
uv run my-assistant evaluate                # F1 fuera de distribución -> reports/real_metrics.json
uv run my-assistant retrain                 # reentrena añadiendo las frases confirmadas en la app
uv run my-assistant predict "manda un whatsapp a juan que llego tarde"
uv run my-assistant serve                   # http://127.0.0.1:8000
```

Todos los pasos escriben logs en consola y en `logs/my_assistant.log`.

### Persistencia (SQLite)

La app guarda en `data/app/assistant.db` (`DB_PATH`) dos tablas:

| Tabla | Qué guarda | Para qué |
| --- | --- | --- |
| `interactions` | Texto, tarea y confianza de sklearn, tarea final, quién decidió, si el LLM falló (`fallback`) y latencia | Monitorización (dashboard) y análisis de discrepancias sklearn ↔ LLM |
| `actions` | Tarea, campos y estado (`pending` → `confirmed` / `cancelled` / `expired`) | Las acciones pendientes sobreviven a reinicios y caducan a los `PENDING_TTL_MINUTES` (30). Las confirmadas son frases etiquetadas por una persona, que sirven para reentrenar |

`/api/confirm` devuelve **410** si la acción caducó y **404** si no existe o ya se resolvió.

## 5. Modelo scikit-learn

- TF-IDF de **palabras** (1-2 gramas) unido a TF-IDF de **caracteres** (`char_wb`, 2-5 gramas,
  `min_df=2`), ambos sin acentos y con `sublinear_tf`, + `LogisticRegression(class_weight="balanced")`.
  Los n-gramas de caracteres se añadieron en el III para reconocer grafías que no salen en el
  entrenamiento («whats», «was», «wsp» comparten trozos con «whatsapp»).
- Particiones oficiales de MASSIVE (train/dev/test). `C` se elige en dev entre {1, 3, 10, 30};
  se reentrena en train+dev y se evalúa en test.
- Persistencia con `joblib` en `models/intent_classifier.joblib` (3 MB).
- Si la probabilidad máxima < `CONFIDENCE_THRESHOLD` (0.5) la frase se trata como `other`.

**Métricas en test** (2 960 frases, `reports/metrics.json`, C=30): accuracy **0.972**, F1 macro **0.934**
(el modelo solo de palabras del Proyecto II daba 0.966 y 0.920).

| Clase | Precisión | Recall | F1 | Soporte |
| --- | --- | --- | --- | --- |
| send_email | 0.858 | 0.920 | 0.888 | 112 |
| create_event | 0.856 | 0.880 | 0.868 | 209 |
| send_whatsapp | 0.989 | 1.000 | 0.995 | 91 |
| other | 0.987 | 0.981 | 0.984 | 2548 |

### Test fuera de distribución (feedback del Proyecto II)

El F1 casi perfecto de `send_whatsapp` está inflado: test y entrenamiento salen de las mismas
plantillas sintéticas. Para medirlo de forma honesta, `my-assistant evaluate` usa
`data/real/real_test.csv` (300 frases que nunca se usan para entrenar: 100 escritas por mí y 200
generadas con ChatGPT) y guarda F1 por clase, matriz de confusión, desglose por autor y los fallos
en `reports/real_metrics.json`; con `--with-ai` mide también el LLM.

| F1 | Test MASSIVE | Fuera de distribución, solo palabras (II) | Fuera de distribución, palabras + caracteres (III) |
| --- | --- | --- | --- |
| send_email | 0.888 | 0.500 | 0.514 |
| create_event | 0.868 | 0.516 | 0.593 |
| send_whatsapp | **0.995** | **0.520** | **0.630** |
| other | 0.984 | 0.327 | 0.318 |
| **F1 macro** | 0.934 | 0.466 | 0.514 |

Recall de `send_whatsapp` por origen de las frases:

| Origen | Frases | Solo palabras | Palabras + caracteres |
| --- | --- | --- | --- |
| Escritas por mí (`RA`) | 100 | 0.61 | 0.71 |
| Generadas con ChatGPT | 140 | 0.18 | 0.32 |

En mis frases, según cómo se escribe «WhatsApp» (aciertos, antes → después):

| `whatsapp` | `wasap` | `wsp` | `was` | `whats` | `wass` |
| --- | --- | --- | --- | --- | --- |
| 17/17 → 17/17 | 12/15 → 11/15 | 12/17 → 11/17 | 7/16 → 11/16 | 7/18 → 14/18 | 6/17 → 7/17 |

Conclusiones:

- Confirma el feedback: con las grafías del móvil el modelo cae de 0.995 a 0.52-0.63 de F1 en WhatsApp.
- Los n-gramas de caracteres ayudan donde la grafía se parece a «whatsapp» («whats», «was») y mejoran
  también el test de MASSIVE, pero tienen un coste: 12 de las 40 frases `other` que mencionan WhatsApp
  («borra el chat de whatsapp…») pasan a clasificarse como envío (antes 5).
- El cambio se decidió después de ver estos errores, así que el test fuera de distribución ya no es del
  todo independiente de esa decisión (los hiperparámetros sí se eligieron en dev).
- El límite real son los datos: las frases de WhatsApp de entrenamiento son plantillas. Lo que de verdad
  lo arregla es reentrenar con frases reales, que es lo que hace `retrain` con las confirmadas en la app.

### sklearn frente al LLM (Groq) en el mismo test

`my-assistant evaluate --with-ai` envía las 300 frases a Groq (`qwen/qwen3.8-27b`), igual que la app:

| F1 | sklearn (palabras + caracteres) | Groq |
| --- | --- | --- |
| send_email | 0.514 | 0.952 |
| create_event | 0.593 | 1.000 |
| send_whatsapp | 0.630 | 0.994 |
| other | 0.318 | 0.974 |
| **F1 macro** | **0.514** | **0.980** |
| Accuracy | 0.533 | 0.990 |

- Groq acierta el 99 % tanto en mis frases como en las generadas con ChatGPT, así que el resultado
  no depende de que el test lo haya escrito otro LLM.
- Sus 3 fallos: una frase de WhatsApp tomada por correo y 2 frases `other` que mencionan WhatsApp
  tomadas por envío.
- En 2 de las 300 llamadas Groq falló y respondió sklearn (`FallbackAIClient`); se cuentan aparte
  (`fallbacks` en `reports/real_metrics.json`) y están incluidas en la cifra de Groq.

Esto justifica el diseño de la app: **decide el LLM**, sklearn queda como respaldo cuando el LLM falla
y como referencia, y el dashboard vigila cuántas veces discrepan.

- `my-assistant retrain` añade al entrenamiento las frases que los usuarios han confirmado en la app
  (etiquetadas por una persona), sin duplicados y excluyendo las del test.

Detalles del test: [`data/real/README.md`](data/real/README.md).

## 6. Borde IA (Groq)

Con `AI_PROVIDER=groq`, **el LLM de Groq clasifica cada mensaje** y, en la
misma llamada, extrae los campos en JSON: `to/subject/body` (correo), `title/date/time` (evento)
o `to/message` (WhatsApp). Así entiende variantes que sklearn no ha visto al entrenar
(«wasa», «guasap», faltas de ortografía…).

El modelo sklearn se ejecuta **siempre**:

- con un LLM, su predicción se devuelve (`sklearn_intent`, `sklearn_confidence`) y las
  discrepancias con el LLM quedan en los logs, para medirlas y reentrenar en el III;
- en modo `mock` o si el LLM falla, **es sklearn quien decide la tarea** y el mock extrae los campos.

La respuesta de `/api/chat` indica quién decidió en `intent_source` (`groq` o `sklearn`).
Ambos modos cumplen el contrato tipado `AIClient` (`analyze(text, fallback_intent)` y
`extract(task, text)`, en `src/my_assistant/ai/client.py`).

| `AI_PROVIDER` | Proveedor | Tarea / API | Modelo por defecto | Variables |
| --- | --- | --- | --- | --- |
| `mock` | Reglas/regex locales, sin red. **Es el que corre en tests y CI.** | — | — | — |
| `groq` | [Groq](https://console.groq.com) (SDK `groq`) | Chat completions con `response_format={"type": "json_object"}` | `qwen/qwen3.8-27b` | `GROQ_API_KEY`, `GROQ_MODEL` |

**Robustez:** si falta la clave se usa el mock. Si el proveedor falla (red, cuota, JSON
inválido o una tarea desconocida), se registra un warning y esa petición la resuelven sklearn
(tarea) y el mock (campos) mediante `FallbackAIClient`.
`AI_TIMEOUT` (10 s) limita cada llamada, para que un proveedor lento no deje al usuario esperando.
`RATE_LIMIT_PER_MINUTE` (30) limita las peticiones por cliente a `/api/chat`, `/api/analyze`,
`/api/predict` y `/api/confirm`: al superarlo la API responde **429** con `Retry-After`, lo que
protege la cuota de Groq en el despliegue público.

Para usar Groq, en `.env`:

```dotenv
AI_PROVIDER=groq
GROQ_API_KEY=gsk_...
```

## 7. API y validación de campos

Documentación interactiva (OpenAPI) en `http://127.0.0.1:8000/docs`. Contrato pydantic en
[`api/schemas.py`](src/my_assistant/api/schemas.py) (`contract_version: "1.0"`).

| Método | Ruta | Qué hace |
| --- | --- | --- |
| `GET` | `/health` | Estado del servicio y proveedor de IA activo |
| `POST` | `/api/predict` | Solo sklearn: tarea, confianza, umbral y probabilidad de cada clase |
| `POST` | `/api/analyze` | sklearn + LLM + validación de campos, **sin crear acción** |
| `POST` | `/api/chat` | Lo mismo que `analyze` y, si es accionable, crea una acción pendiente (`action_id`) |
| `POST` | `/api/confirm` | Confirma (con `fields` corregidos opcionales) o cancela. 422 si faltan campos obligatorios, 410 si caducó, 404 si no existe |
| `GET` | `/api/actions` | Historial de acciones (con el resultado de su ejecución), filtrable por `status` |
| `GET` | `/api/metrics` · `/api/interactions` · `/api/logs` | Datos del dashboard (protegidos con `ADMIN_TOKEN` si está definido) |
| `GET` | `/api/actions/{id}/calendar.ics` | Descarga el evento de una acción confirmada como `.ics` |

```powershell
curl -X POST http://127.0.0.1:8000/api/analyze -H "Content-Type: application/json" -d '{\"text\": \"añade al calendario dentista mañana a las cinco\"}'
```

**Validación y normalización** ([`assistant/fields.py`](src/my_assistant/assistant/fields.py)).
Lo que extrae el LLM (o el mock) es texto libre; antes de proponer la acción se convierte en datos
ejecutables y se vuelve a validar lo que el usuario edite en la tarjeta:

| Tarea | Campos | Normalización | Obligatorios |
| --- | --- | --- | --- |
| Correo | `to`, `to_name`, `subject`, `body` | Nombre → email con la agenda; formato de email | `to` (email válido) |
| Evento | `title`, `date`, `time` | «mañana», «el viernes», «15 de diciembre», «15/12» → `AAAA-MM-DD`; «a las cinco», «17:30», «mediodía» → `HH:MM` | `title`, `date` |
| WhatsApp | `to`, `phone`, `message` | Nombre → teléfono con la agenda; teléfono → dígitos con prefijo (`34…`) | `message` (sin teléfono, WhatsApp deja elegir el contacto) |

Las horas de 1 a 7 sin «de la mañana» se interpretan como de la tarde («dentista a las cinco» →
17:00). Las fechas relativas usan la zona horaria `TIMEZONE` (Europe/Madrid).

**Agenda de contactos** ([`contacts.py`](src/my_assistant/contacts.py)): `data/app/contacts.json`
(`CONTACTS_PATH`, no versionado porque tiene datos personales). Si no existe se usa
[`data/contacts.example.json`](data/contacts.example.json), con contactos ficticios. La búsqueda
ignora mayúsculas, tildes, artículos y posesivos, y admite alias («mi madre» → Mamá).

### Ejecución de las acciones

Al confirmar, cada tarea pasa por su ejecutor ([`executors.py`](src/my_assistant/executors.py)),
intercambiable como el cliente de IA. El resultado (`sent`, `ready`, `simulated` o `failed`) se
guarda en `actions.execution` y se muestra en el chat con sus enlaces.

| Tarea | `EXECUTION_MODE=live` | `EXECUTION_MODE=dry_run` (por defecto, tests y CI) |
| --- | --- | --- |
| Correo | Envío por SMTP (Gmail: `smtp.gmail.com:587` + contraseña de aplicación) | No se envía; enlace `mailto:` con el correo redactado |
| Evento | `.ics` descargable (horas en UTC) + enlace «Añadir a Google Calendar» | Igual |
| WhatsApp | Enlace `wa.me/<teléfono>?text=…` que abre WhatsApp con el mensaje escrito | Igual |

El calendario y WhatsApp no necesitan credenciales: el usuario abre el enlace y guarda o envía.
WhatsApp no permite enviar mensajes personales por API sin WhatsApp Business (de pago), por eso
se usa `wa.me`. Para enviar correos de verdad, en `.env`:

```dotenv
EXECUTION_MODE=live
SMTP_USER=tu_cuenta@gmail.com
SMTP_PASSWORD=contraseña_de_aplicación   # https://myaccount.google.com/apppasswords
```

Si falla el envío (credenciales, red), la acción queda como `failed`, la API no se cae y se
ofrece el `mailto:` como alternativa. La contraseña nunca se escribe en los logs.

## 8. Dashboard de monitorización

`http://127.0.0.1:8000/dashboard` (enlace «Monitorización →» en el chat). Es una página
HTML + JavaScript sin dependencias externas que **consume el backend real** cada 10 segundos:

| Bloque | Fuente | Qué muestra |
| --- | --- | --- |
| Estado | `GET /api/metrics` → `service` | Salud, versión, proveedor y modelo de IA, modo de ejecución, tiempo en marcha |
| KPIs | `usage` (SQLite) | Mensajes, tasa de confirmación, latencia p50/p95, % de fallback a sklearn, % de discrepancias sklearn ↔ LLM |
| Gráficos | `usage` | Mensajes por día, tareas detectadas, estado de las acciones y resultado de su ejecución |
| Modelo | `reports/metrics.json` y `reports/real_metrics.json` | F1 por clase en el test de MASSIVE y en el test fuera de distribución |
| Tablas | `GET /api/interactions`, `GET /api/actions` | Últimos mensajes (resaltadas las discrepancias) y últimas acciones |
| Logs | `GET /api/logs` | Últimos registros del servidor, filtrables por nivel (buffer en memoria) |

Los mensajes y las acciones contienen datos personales, así que en un despliegue público
`ADMIN_TOKEN` protege `/api/metrics`, `/api/logs`, `/api/interactions` y `/api/actions`
(cabecera `Authorization: Bearer <token>`); el dashboard lo pide al abrirse. Sin `ADMIN_TOKEN`
(desarrollo local) están abiertos. El chat y `/health` siempre son públicos.

Dashboard del despliegue en Render tras enviar desde el chat «Manda un correo a juan, llego sobre las 14:00»
y confirmarlo: Groq decide la tarea (sklearn coincide con un 99 %), la acción queda confirmada y, al estar en
`dry_run`, el correo se simula; se ven también la latencia, el F1 del modelo actual y los logs del contenedor:

![Dashboard en Render](docs/dashboard_render_1.png)
![Dashboard en Render: mensajes, acciones y logs](docs/dashboard_render_2.png)

## 9. Docker y despliegue

```powershell
docker compose up --build       # http://localhost:8000 (chat) y http://localhost:8000/dashboard
```

La imagen (`python:3.13-slim` + `uv sync --locked --no-dev`) usa el modelo versionado, corre con un
usuario sin privilegios y arranca por defecto en `AI_PROVIDER=mock` y `EXECUTION_MODE=dry_run`;
`docker compose` lee tu `.env` si existe y guarda la base de datos en un volumen.

**Render** ([`render.yaml`](render.yaml), Blueprint): construye el `Dockerfile` y despliega
solo cuando el CI de GitHub ha pasado (`autoDeployTrigger: checksPass`). En Render:

1. *New → Blueprint* y elegir este repositorio.
2. Introducir `GROQ_API_KEY` cuando lo pida (el resto de variables vienen del Blueprint;
   `ADMIN_TOKEN` se genera solo y se consulta en *Environment*).
3. Esperar al primer despliegue y abrir la URL. Este proyecto está desplegado en
   <https://my-assistant-gcxk.onrender.com>.

En el despliegue público `EXECUTION_MODE` es siempre `dry_run`: nadie puede enviar correos desde
tu cuenta. El plan gratuito se duerme tras 15 min sin uso (el primer acceso tarda ~1 min) y su
disco es efímero: la base de datos SQLite se vacía cada vez que el contenedor se reinicia.

**Servidor siempre despierto.** Un cronjob externo en [cron-job.org](https://cron-job.org) hace
`GET /health` cada 10 minutos (timeout de 30 s), así que el servicio no llega a dormirse:

- la web responde al instante, sin el minuto de arranque en frío;
- los datos del dashboard se conservan mientras no haya un nuevo despliegue (al dormirse y
  despertar, el contenedor arranca de cero y SQLite se vaciaría);
- `/health` no llama a Groq, no cuenta para el límite de peticiones ni aparece en las métricas;
- si el ping falla 3 veces seguidas (30 min), cron-job.org avisa por email, y también cuando
  vuelve a funcionar.

El cronjob vive fuera del repositorio y se desactivará al terminar la corrección para no agotar
las 750 horas mensuales del plan gratuito de Render.

## 10. Tests

```powershell
uv run pytest                   # todo
uv run pytest -m integration    # solo integración (usa el modelo real entrenado)
```

Cubren: mapeo de etiquetas y datos sintéticos, entrenamiento/persistencia/carga/inferencia
del modelo sklearn (con un modelo pequeño de fixture), cliente mock, cliente Groq con un
cliente falso (clasificación, parseo, modo JSON, errores, fallback), lectura de la clave de Groq desde el
entorno, descarga de MASSIVE con un tarball falso (checksum, idempotencia, errores), repositorio
SQLite (ciclo de vida y caducidad de acciones, persistencia entre reinicios, frases etiquetadas),
fechas, horas, emails y teléfonos en español, agenda de contactos y la API (`/predict`, `/analyze`,
chat, confirmación con campos editados, 404/410/422, historial, registro de fallback del LLM) y los
ejecutores (SMTP falso con STARTTLS/SSL y errores, `.ics` en UTC y de día completo, enlaces de
Google Calendar y `wa.me`, migración del esquema SQLite). En el III se añaden las métricas
agregadas, los endpoints del dashboard y el `ADMIN_TOKEN` (401 sin token, Bearer y `?token=`), los logs
recientes, la evaluación fuera de distribución (validación del CSV, F1, matriz de confusión, LLM falso),
el dataset de reentrenamiento (duplicados y exclusión del test real) y el límite de peticiones (429).
153 tests; ninguno hace llamadas de red.

## 11. Integración continua

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) se ejecuta en cada push a `main`/`master`
y en cada pull request, siempre con `AI_PROVIDER=mock` y sin claves:

1. **lint**: `ruff check` (pycodestyle, pyflakes, isort, pyupgrade y bugbear).
2. **tests**: `uv sync --locked`, tests unitarios y test de integración con el modelo versionado.
3. **pipeline**: `download → prepare → train → predict` desde cero (MASSIVE se cachea entre ejecuciones), comprueba que el F1 macro en test sea
   ≥ 0.85, repite el test de integración con el modelo reentrenado y sube modelo + métricas
   como artefacto de la ejecución.
4. **docker**: construye la imagen, arranca el contenedor y comprueba `/health`, `/api/analyze`
   y `/dashboard`.

Render solo despliega cuando todos estos jobs están en verde.

## 12. Trabajo futuro

- Integración directa con Google Calendar API (OAuth) para crear el evento sin pasos del usuario.
- Autenticación de usuarios (hoy el chat es público y el dashboard usa un token compartido).
- Base de datos gestionada (PostgreSQL) en lugar de SQLite para no perder datos al redesplegar.
- Alertas automáticas cuando suban la latencia o el porcentaje de fallback del LLM.
