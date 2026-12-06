"""Execute all Jupyter notebooks in-process (avoiding ZMQ loopback hangs) and save real cell outputs."""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import os
from pathlib import Path
from typing import Any, Dict, List

import nbformat
import pandas as pd
from IPython.display import Image

from src.config import PROJECT_ROOT

NB_DIR = PROJECT_ROOT / "notebooks"


def execute_notebook_in_process(nb_path: Path) -> None:
    """Execute every code cell of `nb_path` in its own directory and populate real outputs."""
    nb = nbformat.read(nb_path, as_version=4)
    orig_cwd = os.getcwd()
    os.chdir(nb_path.parent)

    displayed_items: List[Dict[str, Any]] = []

    def _capture_display(*objs: Any, **kwargs: Any) -> None:
        for obj in objs:
            if isinstance(obj, Image) and obj.filename and Path(obj.filename).exists():
                b64 = base64.b64encode(Path(obj.filename).read_bytes()).decode("ascii")
                displayed_items.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"image/png": b64, "text/plain": f"<IPython.core.display.Image: {Path(obj.filename).name}>"},
                        metadata={},
                    )
                )
            elif isinstance(obj, pd.DataFrame):
                displayed_items.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"text/html": obj.to_html(), "text/plain": obj.to_string()},
                        metadata={},
                    )
                )

    import IPython.display as ipydisp
    orig_display = ipydisp.display
    ipydisp.display = _capture_display
    namespace: Dict[str, Any] = {"__name__": "__main__", "display": _capture_display}
    exec_count = 0

    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            exec_count += 1
            cell.execution_count = exec_count
            cell.outputs = []
            displayed_items.clear()

            src = cell.source
            buf = io.StringIO()
            last_val = None
            tree = ast.parse(src, mode="exec")
            with contextlib.redirect_stdout(buf):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = ast.Expression(tree.body.pop().value)
                    if tree.body:
                        exec(compile(tree, filename=str(nb_path), mode="exec"), namespace)
                    last_val = eval(compile(last_expr, filename=str(nb_path), mode="eval"), namespace)
                else:
                    exec(compile(tree, filename=str(nb_path), mode="exec"), namespace)

            out_text = buf.getvalue()
            if out_text:
                cell.outputs.append(nbformat.v4.new_output(output_type="stream", name="stdout", text=out_text))

            cell.outputs.extend(displayed_items)

            if last_val is not None:
                if isinstance(last_val, pd.DataFrame):
                    cell.outputs.append(
                        nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=exec_count,
                            data={"text/html": last_val.to_html(), "text/plain": last_val.to_string()},
                            metadata={},
                        )
                    )
                else:
                    cell.outputs.append(
                        nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=exec_count,
                            data={"text/plain": repr(last_val)},
                            metadata={},
                        )
                    )
    finally:
        ipydisp.display = orig_display
        os.chdir(orig_cwd)

    nbformat.write(nb, nb_path)
    print(f"Executed and saved {nb_path.name} ({exec_count} code cells)", flush=True)


if __name__ == "__main__":
    for nb_file in sorted(NB_DIR.glob("*.ipynb")):
        execute_notebook_in_process(nb_file)
