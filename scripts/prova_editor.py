"""Arranca el editor del notebook fuera de Jupyter y escribe su URL en results/_prep_logs/editor_url.txt."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decorador_ar import notebook_workflow as workflow  # noqa: E402
from decorador_ar.editor_web import start_editor  # noqa: E402
from decorador_ar.photo import Segmenter  # noqa: E402


def main():
    logs = ROOT / "results" / "_prep_logs"
    logs.mkdir(parents=True, exist_ok=True)
    url_file = logs / "editor_url.txt"
    url_file.unlink(missing_ok=True)
    output = ROOT / "results" / "editor-prueba"
    output.mkdir(parents=True, exist_ok=True)
    print("Cargando modelos y vistas...", flush=True)
    segmenter = Segmenter()
    scenes = (workflow.load_scenes(ROOT, segmenter) | workflow.load_furniture_stock(ROOT, segmenter)
              | workflow.load_support_scenes(ROOT, segmenter) | workflow.load_extra_scenes(ROOT, segmenter))
    server = start_editor(scenes, "bonus_02", output)
    url_file.write_text(server.url, encoding="utf-8")
    print("Editor listo en:", server.url, flush=True)
    print("Los PNG exportados se guardan en", output, flush=True)
    print("Deja esta ventana abierta; ciérrala para apagar el editor.", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
