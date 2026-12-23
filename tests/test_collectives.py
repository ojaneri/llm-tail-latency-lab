from benchmarks.collectives import _sizes, fit_alpha_beta


def test_sizes_are_powers_of_two_plus_extra():
    assert _sizes(1024, 8192, [7168]) == [1024, 2048, 4096, 7168, 8192]


def test_fit_recovers_ring_alpha_beta():
    p, alpha, beta = 8, 5e-6, 1 / 50e9
    rows = [(m, 2 * (p - 1) * alpha + 2 * (p - 1) / p * m * beta) for m in (1024, 2**20, 2**24)]
    f = fit_alpha_beta("all_reduce", p, rows)
    assert abs(f["alpha_s"] / alpha - 1) < 1e-6
    assert abs(f["beta_s_per_byte"] / beta - 1) < 1e-6


def test_fit_recovers_pairwise_alltoall():
    p, alpha, beta = 4, 3e-6, 1 / 40e9
    rows = [(m, (p - 1) * alpha + (p - 1) / p * m * beta) for m in (4096, 2**22)]
    f = fit_alpha_beta("all_to_all", p, rows)
    assert abs(f["alpha_s"] / alpha - 1) < 1e-6
    assert abs(f["link_bandwidth_bytes_per_s"] * beta - 1) < 1e-6
