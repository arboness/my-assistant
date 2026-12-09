"""CLI del pipeline: download -> prepare -> train -> evaluate / retrain -> predict / serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from my_assistant.config import Settings, get_settings
from my_assistant.logging_conf import setup_logging

logger = logging.getLogger("my_assistant.cli")


def cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    """Descarga MASSIVE (es-ES) en ``settings.raw_data_path`` y verifica su SHA-256.

    Args:
        args: Argumentos (``force``).
        settings: Ajustes con la ruta de los datos en bruto.

    Returns:
        Código de salida (0 si todo va bien).
    """
    from my_assistant.data.download import download_massive

    download_massive(settings.raw_data_path, force=args.force)
    return 0


def cmd_prepare(args: argparse.Namespace, settings: Settings) -> int:
    """Genera el dataset procesado a partir de MASSIVE + ejemplos sintéticos.

    Args:
        args: Argumentos (``n_synthetic``, ``seed``).
        settings: Ajustes con las rutas de entrada y salida.

    Returns:
        Código de salida (0 si todo va bien).
    """
    from my_assistant.data.dataset import prepare

    prepare(settings.raw_data_path, settings.processed_data_path, n_synthetic=args.n_synthetic, seed=args.seed)
    return 0


def cmd_train(args: argparse.Namespace, settings: Settings) -> int:
    """Entrena el clasificador, guarda el modelo y las métricas, e imprime un resumen.

    Args:
        args: Argumentos de la CLI (sin opciones propias).
        settings: Ajustes con las rutas de datos, modelo y métricas.

    Returns:
        Código de salida (0 si todo va bien).
    """
    from my_assistant.data.dataset import load_processed
    from my_assistant.model.train import train

    metrics = train(load_processed(settings.processed_data_path), settings.model_path, settings.metrics_path)
    summary = {
        "best_C": metrics["best_C"],
        "dev_f1_macro": metrics["dev_f1_macro"],
        "test_accuracy": metrics["test"]["accuracy"],
        "test_f1_macro": metrics["test"]["f1_macro"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _evaluate_real(settings: Settings, with_ai: bool = False, pause: float = 0.0) -> dict:
    """Evalúa el modelo guardado con el test fuera de distribución y escribe ``reports/real_metrics.json``."""
    from my_assistant.model.evaluate import evaluate_real, load_real
    from my_assistant.model.predict import IntentClassifier

    df = load_real(settings.real_test_path)
    classifier = IntentClassifier.load(settings.model_path, settings.confidence_threshold)
    ai_client = None
    if with_ai:
        from my_assistant.ai.client import build_ai_client

        ai_client = build_ai_client(settings.ai_provider, settings.ai_token, settings.ai_model, settings.ai_timeout)
    result = evaluate_real(classifier, df, ai_client, ai_pause=pause)
    settings.real_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    settings.real_metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    """Evalúa el modelo con el test fuera de distribución (``data/real/real_test.csv``).

    Args:
        args: Argumentos (``with_ai``: medir también la tarea que decide el LLM).
        settings: Ajustes con las rutas del test real, el modelo y el informe.

    Returns:
        Código de salida (0 si todo va bien, 1 si el test real está vacío o no es válido).
    """
    result = _evaluate_real(settings, with_ai=args.with_ai, pause=args.pause)
    keys = ("n", "support", "accuracy", "f1_macro", "f1_per_class", "by_author")
    summary = {k: result[k] for k in keys if k in result}
    if "ai" in result:
        ai_keys = ("provider", "fallbacks", "accuracy", "f1_macro", "f1_per_class", "by_author")
        summary["ai"] = {k: result["ai"][k] for k in ai_keys if k in result["ai"]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_retrain(args: argparse.Namespace, settings: Settings) -> int:
    """Reentrena añadiendo las frases confirmadas en la app y vuelve a evaluar con las reales.

    Args:
        args: Argumentos de la CLI (sin opciones propias).
        settings: Ajustes con las rutas de datos, base de datos, modelo y métricas.

    Returns:
        Código de salida (0 si todo va bien).
    """
    from my_assistant.data.dataset import load_processed
    from my_assistant.model.evaluate import build_retrain_dataset, load_real
    from my_assistant.model.train import train
    from my_assistant.storage import Repository

    repo = Repository(settings.db_path)
    examples = repo.labeled_examples()
    repo.close()
    try:
        exclude = load_real(settings.real_test_path)["text"].tolist()
    except (FileNotFoundError, ValueError):
        exclude = []
    df, added = build_retrain_dataset(load_processed(settings.processed_data_path), examples, exclude)
    logger.info("Frases confirmadas en la app: %d; añadidas al entrenamiento: %d", len(examples), added)
    metrics = train(df, settings.model_path, settings.metrics_path)
    summary = {"app_examples": len(examples), "added": added, "test_f1_macro": metrics["test"]["f1_macro"]}
    try:
        summary["real_f1_macro"] = _evaluate_real(settings)["f1_macro"]
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Sin evaluación fuera de distribución: %s", exc)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace, settings: Settings) -> int:
    """Procesa un texto con el asistente completo e imprime la propuesta en JSON.

    Args:
        args: Argumentos (``text``: lista de palabras).
        settings: Ajustes del modelo y del proveedor de IA.

    Returns:
        Código de salida (0 si todo va bien).
    """
    from my_assistant.api.app import build_service

    reply = build_service(settings).handle(" ".join(args.text)).to_dict()
    print(json.dumps(reply, indent=2, ensure_ascii=False))
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    """Arranca el servidor web del chat con uvicorn.

    Args:
        args: Argumentos (``host``, ``port``).
        settings: Ajustes de la aplicación.

    Returns:
        Código de salida (0 al detener el servidor).
    """
    import uvicorn

    from my_assistant.api.app import create_app

    uvicorn.run(create_app(settings=settings), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Define los subcomandos ``download``, ``prepare``, ``train``, ``evaluate``, ``retrain``, ``predict`` y ``serve``.

    Returns:
        El parser de argumentos.
    """
    parser = argparse.ArgumentParser(prog="my-assistant", description="Asistente: correo, calendario y WhatsApp")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Descarga MASSIVE es-ES en data/raw/ (verifica SHA-256)")
    p.add_argument("--force", action="store_true", help="Descargar aunque ya exista")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("prepare", help="raw MASSIVE -> data/processed/assistant_dataset.csv")
    p.add_argument("--n-synthetic", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="Entrena el clasificador sklearn y guarda modelo + métricas")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Evalúa el modelo fuera de distribución -> reports/real_metrics.json")
    p.add_argument("--with-ai", action="store_true", help="Medir también la tarea que decide el LLM (usa la API)")
    p.add_argument("--pause", type=float, default=2.0, help="Segundos entre llamadas al LLM (con --with-ai)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("retrain", help="Reentrena añadiendo las frases confirmadas en la app")
    p.set_defaults(func=cmd_retrain)

    p = sub.add_parser("predict", help="Clasifica un texto y muestra la propuesta")
    p.add_argument("text", nargs="+")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("serve", help="Lanza el chat web")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de la CLI.

    Args:
        argv: Argumentos (por defecto ``sys.argv[1:]``).

    Returns:
        Código de salida: 0 si va bien, 1 si falta un fichero, falla la red o hay un error de configuración.
    """
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        return args.func(args, settings)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
