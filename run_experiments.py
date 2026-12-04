"""Execute the experiment notebook and retain its plots and explanations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import nbformat
from nbclient import NotebookClient


def execute_in_process(notebook, project: Path, report_cell) -> None:
    """Run actual IPython cells and retain rich displays, without local sockets."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from traitlets.config import Config

    shell = InteractiveShell.instance(config=Config({"HistoryManager": {"enabled": False}}))
    original_directory = Path.cwd()
    execution_count = 0
    try:
        os.chdir(project)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            report_cell(cell, index)
            execution_count += 1
            cell.execution_count = execution_count
            cell.outputs = []
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
            if captured.stderr:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
            for rich in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output(
                    "display_data", data=rich.data, metadata=rich.metadata or {},
                ))
            error = result.error_before_exec or result.error_in_exec
            if error is not None:
                cell.outputs.append(nbformat.v4.new_output(
                    "error", ename=type(error).__name__, evalue=str(error),
                    traceback=traceback.format_exception(type(error), error, error.__traceback__),
                ))
                raise RuntimeError(f"Notebook cell {index + 1} failed: {error}") from error
        notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
    finally:
        os.chdir(original_directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use one seed and fewer rounds/restarts")
    parser.add_argument("--kernel", action="store_true", help="Use a separate Jupyter kernel instead of in-process IPython")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per cell in --kernel mode")
    parser.add_argument("--output", type=Path, help="Save an executed copy instead of updating the main notebook")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    source = project / "DPFL_GGC_experiments.ipynb"
    output = args.output.resolve() if args.output else source
    notebook = nbformat.read(source, as_version=4)
    cache = project / ".cache"
    kernel_root = cache / "jupyter" / "kernels" / "dpfl_ggc"
    kernel_root.mkdir(parents=True, exist_ok=True)
    (kernel_root / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "DPFL experiments (current Python)", "language": "python",
    }), encoding="utf-8")
    runtime_environment = {
        "DPFL_GGC_QUICK": "1" if args.quick else "0",
        "IPYTHONDIR": str(cache / "ipython"),
        "JUPYTER_RUNTIME_DIR": str(cache / "jupyter_runtime"),
        "JUPYTER_CONFIG_DIR": str(cache / "jupyter_config"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "JUPYTER_PATH": str(cache / "jupyter") + (os.pathsep + os.environ["JUPYTER_PATH"] if os.environ.get("JUPYTER_PATH") else ""),
    }
    for key in ("IPYTHONDIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(runtime_environment[key]).mkdir(parents=True, exist_ok=True)
    previous_environment = {key: os.environ.get(key) for key in runtime_environment}
    os.environ.update(runtime_environment)
    def report_cell(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Executing cell {cell_index + 1}/{len(notebook.cells)}", flush=True)
    print(f"Executing {source.name} with {sys.executable}", flush=True)
    try:
        if args.kernel:
            client = NotebookClient(
                notebook, timeout=args.timeout, startup_timeout=45, kernel_name="dpfl_ggc",
                resources={"metadata": {"path": str(project)}}, on_cell_start=report_cell,
            )
            client.execute()
        else:
            execute_in_process(notebook, project, report_cell)
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
    print(f"Executed notebook saved to {output}")
    print(f"Exports: {project / 'results' / ('quick' if args.quick else 'full')}")


if __name__ == "__main__":
    main()
