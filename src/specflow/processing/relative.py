"""Functions of the shell wavenumber over a window-mean rate, written to the window."""

from pathlib import Path

import h5py

from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.shells import WAVENUMBER, ShellWavenumbers, SpectralFlux
from specflow.physics.spectra import RelativeSpectrum
from specflow.processing.export import dataset_attributes
from specflow.processing.statistics import read_window_statistic


def write_relative_flux(
    path: Path | str, mesh: Mesh, name: str, label: str, flux: str, rate: str
) -> None:
    """Write the mean flux over the mean rate as ``name``."""
    _write(path, mesh, name, label, flux, rate, cumulative=False)


def write_relative_dissipation(
    path: Path | str, mesh: Mesh, name: str, label: str, budget: str, rate: str
) -> None:
    """Write the dissipation within the shells over the mean rate as ``name``."""
    _write(path, mesh, name, label, budget, rate, cumulative=True)


def _write(
    path: Path | str,
    mesh: Mesh,
    name: str,
    label: str,
    spectrum: str,
    rate: str,
    *,
    cumulative: bool,
) -> None:
    window = read_window_statistic(path)
    function: Expression = Capture(spectrum, window[f"mean/{spectrum}"].to(mesh.device))
    if cumulative:
        function = SpectralFlux(function)
    relative = RelativeSpectrum(
        function, Capture(rate, window[f"mean/{rate}"].to(mesh.device)), label
    )
    values = evaluate(relative, mesh)
    wavenumbers = evaluate(ShellWavenumbers(), mesh).cpu().numpy()
    attributes = dataset_attributes(
        label, [(WAVENUMBER.name, WAVENUMBER.label, wavenumbers)]
    )
    with h5py.File(path, "r+") as statistics:
        if name in statistics:
            return
        dataset = statistics.create_dataset(name, data=values.cpu().numpy())
        dataset.attrs.update(attributes)
