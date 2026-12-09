# Test set fuera de distribución

Frases para medir el modelo **fuera de las plantillas** con las que se generaron las frases de
WhatsApp de entrenamiento. Su F1 en el test de MASSIVE (0.989) está inflado porque test y train
salen de las mismas plantillas; este fichero da una medida sin ese sesgo.

**Este conjunto nunca se usa para entrenar**, solo para evaluar.

## Origen de las frases

| Autor | Frases | Origen |
| --- | --- | --- |
| `RA` | 100 (todas `send_whatsapp`) | Escritas por mí a mano, con las grafías que uso en el móvil: was, wass, wsp, wasap, whats, whatsapp |
| `chatgpt` | 200 | Generadas con ChatGPT (ver abajo) |

Las 200 frases `author=chatgpt` **las generó ChatGPT** a partir de un prompt propio que pedía
variedad de registro y las grafías con que se escribe WhatsApp en el móvil (wasap, wassap, watsap,
was, wasa, wsp, wpp, guasap, «por whats»…), además de casos difíciles de `other` que mencionan
WhatsApp sin pedir enviar nada y de correos/eventos parecidos. No son frases de usuarios reales,
pero sí de un generador distinto e independiente de las plantillas de entrenamiento, y ninguna
coincide con el dataset de entrenamiento.

| Clase (ChatGPT) | Frases |
| --- | --- |
| send_whatsapp | 140 |
| other (mencionan WhatsApp) | 40 |
| send_email | 10 |
| create_event | 10 |

`my-assistant evaluate` desglosa los resultados por autor (`by_author` en `reports/real_metrics.json`),
así que se pueden comparar las frases escritas a mano con las generadas. Para ampliar el test, añade
frases con tu propio `author`.

## Formato (`real_test.csv`)

| Columna | Contenido |
| --- | --- |
| `text` | La frase tal cual la escribiría alguien al asistente (con sus faltas, jerga, abreviaturas…) |
| `label` | `send_email`, `create_event`, `send_whatsapp` u `other` |
| `author` | Iniciales o alias de quien la escribió (para ver la variedad de autores, sin datos personales) |

Ejemplo de filas:

```csv
text,label,author
oye mándale un wasap a mi madre q llego tarde,send_whatsapp,RA
apúntame el dentista el jueves a las 5,create_event,RA
qué tiempo va a hacer mañana,other,RA
```

## Cómo añadir frases escritas por personas

- Unas 100–150 frases repartidas entre las cuatro clases, con al menos 30 de `send_whatsapp`.
- Varios autores: pide a compañeros, amigos y familia que escriban cómo se lo pedirían al asistente,
  **sin enseñarles ejemplos** para no condicionar cómo lo dicen.
- Incluye frases de `other` que se parezcan a las tareas («¿tengo correos nuevos?», «borra el evento
  de mañana») porque son las difíciles.
- Si una frase se presta a dudas, pon la etiqueta que esperaría quien la escribió.

Además de este fichero, cada acción que un usuario **confirma** en la app queda guardada en SQLite
como frase etiquetada por una persona; esas sí se usan para reentrenar.

## Evaluar y reentrenar

```powershell
uv run my-assistant evaluate             # sklearn con estas frases -> reports/real_metrics.json
uv run my-assistant evaluate --with-ai   # además mide la tarea que decide el LLM (usa la API de Groq)
uv run my-assistant retrain              # añade las frases confirmadas en la app y reentrena
```

`retrain` descarta las frases confirmadas que coincidan con alguna de este fichero, para no
contaminar la evaluación, y al terminar vuelve a ejecutar `evaluate`. El dashboard muestra el F1
por clase de `reports/real_metrics.json` junto al del test de MASSIVE.
