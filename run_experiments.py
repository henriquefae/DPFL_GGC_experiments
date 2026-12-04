"""Run the notebook with IPython and save its displayed figures and tables."""

import os
from pathlib import Path
import sys

import nbformat


def main():
    root = Path(__file__).resolve().parent
    notebook_path = root / "DPFL_GGC_experiments.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    # Keep writable caches local; no separate Jupyter process or sockets needed.
    os.environ["IPYTHONDIR"] = str(root / ".cache" / "ipython")
    os.environ["MPLCONFIGDIR"] = str(root / ".cache" / "matplotlib")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from traitlets.config import Config

    shell = InteractiveShell.instance(config=Config({"HistoryManager": {"enabled": False}}))
    original_directory = Path.cwd()
    os.chdir(root)
    try:
        count = 0
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            count += 1
            print(f"Executing cell {index + 1}/{len(notebook.cells)}", flush=True)
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            error = result.error_before_exec or result.error_in_exec
            if error is not None:
                raise RuntimeError(f"Cell {index + 1} failed: {error}") from error
            cell.execution_count = count
            cell.outputs = []
            for name in ("stdout", "stderr"):
                text = getattr(captured, name)
                if text:
                    cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output(
                    "display_data", data=output.data, metadata=output.metadata or {},
                ))
        notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
        nbformat.validate(notebook)
        nbformat.write(notebook, notebook_path)
    finally:
        os.chdir(original_directory)
    print(f"Saved {notebook_path}")


if __name__ == "__main__":
    main()
