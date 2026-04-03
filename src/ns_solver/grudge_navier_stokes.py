from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyopencl as cl
from arraycontext import flatten, outer, unflatten
from pyopencl.tools import ImmediateAllocator, MemoryPool
from pytools import obj_array
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

import grudge.geometry as geo
from grudge import op
from grudge.array_context import PyOpenCLArrayContext
from grudge.discretization import make_discretization_collection
from grudge.dof_desc import FACE_RESTR_INTERIOR
from grudge.reductions import integral
from meshmode.mesh.generation import generate_box_mesh


def _configure_runtime() -> None:
    root = Path(__file__).resolve().parents[2]
    cache_dir = root / ".cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

    warnings.filterwarnings(
        "ignore",
        message=r"`nodal_mass_matrix_for_face` is deprecated.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"`modal_mass_matrix_for_face` is deprecated.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"It was requested that the computed nodes not be cached.*",
        category=UserWarning,
    )


@dataclass(frozen=True)
class TaylorGreenResult:
    steps: int
    final_time: float
    velocity_l2_error: float
    pressure_l2_error: float
    divergence_l2: float


@dataclass(frozen=True)
class TaylorGreenFields:
    result: TaylorGreenResult
    node_x: np.ndarray
    node_y: np.ndarray
    velocity_u: np.ndarray
    velocity_v: np.ndarray
    pressure: np.ndarray


def _choose_opencl_device() -> cl.Device:
    preferred = os.environ.get("NS_SOLVER_CL_DEVICE", "").strip().lower()
    best_score = None
    best_device = None

    for platform in cl.get_platforms():
        for device in platform.get_devices():
            name = f"{platform.name} {device.name}".lower()
            if preferred and preferred in name:
                return device

            score = int(device.max_compute_units)
            if device.type & cl.device_type.GPU:
                score += 1_000_000
            if "nvidia" in name:
                score += 100_000

            if best_score is None or score > best_score:
                best_score = score
                best_device = device

    if best_device is None:
        raise RuntimeError("No OpenCL devices found")

    return best_device


def _device_scalar_to_float(actx: PyOpenCLArrayContext, value) -> float:
    return float(np.asarray(actx.to_numpy(value)).item())


def _make_actx() -> PyOpenCLArrayContext:
    _configure_runtime()
    device = _choose_opencl_device()
    ctx = cl.Context(devices=[device])
    queue = cl.CommandQueue(ctx)
    allocator = MemoryPool(ImmediateAllocator(queue))
    return PyOpenCLArrayContext(queue, allocator=allocator)


class PeriodicNavierStokesDG:
    def __init__(self, actx: PyOpenCLArrayContext, *, nel_1d: int, order: int,
                 viscosity: float) -> None:
        self.actx = actx
        self.order = order
        self.viscosity = viscosity

        coords = tuple(np.linspace(0.0, 2.0 * np.pi, nel_1d + 1) for _ in range(2))
        self.mesh = generate_box_mesh(coords, periodic=(True, True))
        self.dcoll = make_discretization_collection(actx, self.mesh, order=order)
        self.nodes = actx.thaw(self.dcoll.nodes())
        self.normal = geo.normal(actx, self.dcoll, FACE_RESTR_INTERIOR)

        self.scalar_template = self.nodes[0] * 0.0
        self.pressure_solver = self._build_pressure_solver()
        self.domain_area = _device_scalar_to_float(
            actx, integral(self.dcoll, "vol", self.scalar_template + 1.0)
        )

    def taylor_green_velocity(self, t: float):
        decay = np.exp(-2.0 * self.viscosity * t)
        x, y = self.nodes
        return obj_array.new_1d([
            self.actx.np.sin(x) * self.actx.np.cos(y) * decay,
            -self.actx.np.cos(x) * self.actx.np.sin(y) * decay,
        ])

    def taylor_green_pressure(self, t: float):
        decay = np.exp(-4.0 * self.viscosity * t)
        x, y = self.nodes
        return -0.25 * (self.actx.np.cos(2.0 * x) + self.actx.np.cos(2.0 * y)) * decay

    def _interior_face_mass(self, face_flux):
        return op.face_mass(
            self.dcoll,
            op.project(self.dcoll, FACE_RESTR_INTERIOR, "all_faces", face_flux),
        )

    def gradient(self, pressure):
        pressure_tpair = op.local_interior_trace_pair(self.dcoll, pressure)
        central_flux = pressure_tpair.avg * self.normal
        return op.inverse_mass(
            self.dcoll,
            op.weak_local_grad(self.dcoll, pressure)
            - self._interior_face_mass(central_flux),
        )

    def divergence(self, velocity):
        velocity_tpair = op.local_interior_trace_pair(self.dcoll, velocity)
        central_flux = np.dot(velocity_tpair.avg, self.normal)
        return op.inverse_mass(
            self.dcoll,
            op.weak_local_div(self.dcoll, velocity)
            - self._interior_face_mass(central_flux),
        )

    def laplacian(self, field):
        return self.divergence(self.gradient(field))

    def advective_flux(self, velocity_tpair):
        int_flux = np.dot(outer(velocity_tpair.int, velocity_tpair.int), self.normal)
        ext_flux = np.dot(outer(velocity_tpair.ext, velocity_tpair.ext), self.normal)

        speed_int = np.dot(velocity_tpair.int, self.normal)
        speed_ext = np.dot(velocity_tpair.ext, self.normal)
        max_speed = self.actx.np.maximum(
            self.actx.np.abs(speed_int), self.actx.np.abs(speed_ext)
        )

        return 0.5 * (int_flux + ext_flux) - 0.5 * max_speed * velocity_tpair.diff

    def advection_rhs(self, velocity):
        velocity_tpair = op.local_interior_trace_pair(self.dcoll, velocity)
        volume_flux = outer(velocity, velocity)
        return op.inverse_mass(
            self.dcoll,
            op.weak_local_div(self.dcoll, volume_flux)
            - self._interior_face_mass(self.advective_flux(velocity_tpair)),
        )

    def viscosity_rhs(self, velocity):
        return obj_array.new_1d([
            self.viscosity * self.laplacian(velocity[0]),
            self.viscosity * self.laplacian(velocity[1]),
        ])

    def velocity_rhs(self, velocity):
        return self.advection_rhs(velocity) + self.viscosity_rhs(velocity)

    def _assemble_scalar_operator(self, operator) -> np.ndarray:
        flat_template = flatten(self.scalar_template, self.actx)
        n, = flat_template.shape
        matrix = np.zeros((n, n))

        eye = np.eye(n)
        for i in range(n):
            basis_vector = np.ascontiguousarray(eye[:, i])
            basis = unflatten(
                self.scalar_template,
                self.actx.from_numpy(basis_vector),
                self.actx,
            )
            matrix[:, i] = self.actx.to_numpy(flatten(operator(basis), self.actx))

        return matrix

    def _build_pressure_solver(self):
        laplace_matrix = self._assemble_scalar_operator(self.laplacian)
        pinned = laplace_matrix.copy()
        pinned[0, :] = 0.0
        pinned[:, 0] = 0.0
        pinned[0, 0] = 1.0
        return splu(csc_matrix(pinned))

    def solve_pressure(self, velocity_star, dt: float):
        rhs = self.divergence(velocity_star) / dt
        rhs_mean = _device_scalar_to_float(self.actx, integral(self.dcoll, "vol", rhs))
        rhs = rhs - rhs_mean / self.domain_area

        rhs_np = self.actx.to_numpy(flatten(rhs, self.actx))
        rhs_np[0] = 0.0
        pressure_np = self.pressure_solver.solve(rhs_np)
        pressure_np = np.ascontiguousarray(pressure_np)
        pressure = unflatten(
            self.scalar_template,
            self.actx.from_numpy(pressure_np),
            self.actx,
        )
        return pressure


def _remove_mean(solver: PeriodicNavierStokesDG, field):
    mean_value = _device_scalar_to_float(
        solver.actx, integral(solver.dcoll, "vol", field)
    ) / solver.domain_area
    return field - mean_value


def _l2_error(actx: PyOpenCLArrayContext, solver: PeriodicNavierStokesDG, field, exact):
    return _device_scalar_to_float(
        actx, integral(solver.dcoll, "vol", (field - exact) * (field - exact))
    ) ** 0.5


def _vector_l2_error(actx: PyOpenCLArrayContext, solver: PeriodicNavierStokesDG,
                     field, exact) -> float:
    error_density = (
        (field[0] - exact[0]) * (field[0] - exact[0])
        + (field[1] - exact[1]) * (field[1] - exact[1])
    )
    return _device_scalar_to_float(actx, integral(solver.dcoll, "vol", error_density)) ** 0.5


def _dof_array_to_numpy(actx: PyOpenCLArrayContext, field) -> np.ndarray:
    return np.concatenate([actx.to_numpy(group).reshape(-1) for group in field])


def solve_taylor_green_fields(*, nel_1d: int = 4, order: int = 1,
                              viscosity: float = 0.01, dt: float = 0.0025,
                              final_time: float = 0.05) -> TaylorGreenFields:
    actx = _make_actx()
    solver = PeriodicNavierStokesDG(
        actx, nel_1d=nel_1d, order=order, viscosity=viscosity
    )

    velocity = solver.taylor_green_velocity(0.0)
    time = 0.0
    step = 0

    while time < final_time - 1.0e-15:
        dt_step = min(dt, final_time - time)
        velocity_star = velocity + dt_step * solver.velocity_rhs(velocity)
        pressure = solver.solve_pressure(velocity_star, dt_step)
        velocity = velocity_star - dt_step * solver.gradient(pressure)
        time += dt_step
        step += 1

    exact_velocity = solver.taylor_green_velocity(time)
    exact_pressure = _remove_mean(solver, solver.taylor_green_pressure(time))
    pressure = _remove_mean(solver, pressure)
    divergence_l2 = _device_scalar_to_float(
        actx,
        integral(
            solver.dcoll,
            "vol",
            solver.divergence(velocity) * solver.divergence(velocity),
        ),
    ) ** 0.5

    result = TaylorGreenResult(
        steps=step,
        final_time=time,
        velocity_l2_error=_vector_l2_error(actx, solver, velocity, exact_velocity),
        pressure_l2_error=_l2_error(actx, solver, pressure, exact_pressure),
        divergence_l2=divergence_l2,
    )

    return TaylorGreenFields(
        result=result,
        node_x=_dof_array_to_numpy(actx, solver.nodes[0]),
        node_y=_dof_array_to_numpy(actx, solver.nodes[1]),
        velocity_u=_dof_array_to_numpy(actx, velocity[0]),
        velocity_v=_dof_array_to_numpy(actx, velocity[1]),
        pressure=_dof_array_to_numpy(actx, pressure),
    )


def run_taylor_green(*, nel_1d: int = 4, order: int = 1, viscosity: float = 0.01,
                     dt: float = 0.0025, final_time: float = 0.05) -> TaylorGreenResult:
    return solve_taylor_green_fields(
        nel_1d=nel_1d,
        order=order,
        viscosity=viscosity,
        dt=dt,
        final_time=final_time,
    ).result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a naive grudge-based incompressible Navier-Stokes solve."
    )
    parser.add_argument("--nel-1d", type=int, default=4)
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--viscosity", type=float, default=0.01)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--final-time", type=float, default=0.05)
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    result = run_taylor_green(
        nel_1d=args.nel_1d,
        order=args.order,
        viscosity=args.viscosity,
        dt=args.dt,
        final_time=args.final_time,
    )

    print(f"steps={result.steps}")
    print(f"final_time={result.final_time:.6f}")
    print(f"velocity_l2_error={result.velocity_l2_error:.6e}")
    print(f"pressure_l2_error={result.pressure_l2_error:.6e}")
    print(f"divergence_l2={result.divergence_l2:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
