"""Snapshot: guardar y restaurar, y que un snapshot roto no borre el pipeline actual."""
import os


def test_guardar_y_restaurar(pipe, tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_SNAPSHOTS", str(tmp_path / "snaps"))
    pipe.churn("snapshot", "guardar", "--nombre", "prueba")
    (pipe.raiz / "data" / "basura.txt").write_text("no es del snapshot")
    salida = pipe.churn("snapshot", "restaurar", "prueba", "--forzar")
    assert "Restaurado prueba" in salida
    assert not (pipe.raiz / "data" / "basura.txt").exists()
    assert pipe.sql("SELECT count(*) AS n FROM registro")["n"][0] > 0
    assert any((pipe.raiz / "modelos" / "A").glob("v*/modelo_s*.txt"))


def test_snapshot_roto_no_borra_el_pipeline(pipe, tmp_path, monkeypatch):
    snaps = tmp_path / "snaps"
    monkeypatch.setenv("CHURN_SNAPSHOTS", str(snaps))
    pipe.churn("snapshot", "guardar", "--nombre", "roto")
    tar = snaps / "roto.tar"
    with open(tar, "r+b") as f:  # se corta a la mitad, como una copia interrumpida
        f.truncate(os.path.getsize(tar) // 2)
    pipe.churn("snapshot", "restaurar", "roto", "--forzar", ok=False)
    assert (pipe.raiz / "data" / "pipeline.duckdb").exists()
    assert any((pipe.raiz / "modelos" / "A").glob("v*/modelo_s*.txt"))
    assert pipe.sql("SELECT count(*) AS n FROM registro")["n"][0] > 0
