from ns_solver.grudge_navier_stokes import run_taylor_green


def test_taylor_green_smoke():
    result = run_taylor_green(final_time=0.02, dt=0.002, nel_1d=3, order=1)

    assert result.velocity_l2_error < 3.0
    assert result.divergence_l2 < 2.0
