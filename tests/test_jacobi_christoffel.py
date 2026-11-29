import pathlib
import sys
import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import jacobi_christoffel_verify as jcv  # noqa: E402


@pytest.fixture(scope="module")
def summary():
    return jcv.verify_all()


def test_theorem_2_1_jacobi_jacobians_vandermonde_and_gap(summary):
    t2 = summary["theorem_2_1"]
    assert t2["n_instances"] == 72
    assert t2["max_christoffel_weight_err"] < 1e-12
    assert t2["max_da_jacobian_err"] < 1e-7
    assert t2["max_db_jacobian_err"] < 1e-7
    assert t2["max_vandermonde_jacobi_rel_err"] < 1e-12
    assert t2["min_weighted_gap_ratio"] >= 1.0
    assert t2["min_weightfree_gap_ratio"] >= 1.0


def test_theorem_3_1_hankel_christoffel_and_chebyshev_floor(summary):
    t3 = summary["theorem_3_1"]
    assert t3["n_instances"] == 60
    assert t3["max_hankel_gram_err"] < 1e-9
    assert t3["max_christoffel_hankel_rel_err"] < 1e-9
    assert t3["max_sm_kernel_rel_err"] < 1e-9
    assert t3["max_sm_linear_jump_err"] < 1e-9
    assert t3["max_sm_det_rel_err"] < 1e-9
    assert t3["min_cheb_cond_ratio"] >= 1.0


def test_theorem_4_1_greens_function_and_perturbation_envelopes(summary):
    t4 = summary["theorem_4_1"]
    assert t4["n_instances"] == 60
    assert t4["max_greens_res_err"] < 1e-8
    assert t4["min_l1_pert_slack"] >= -1e-12
    assert t4["min_l2_pert_slack"] >= -1e-12
    assert t4["min_linf_dir_slack"] >= -1e-12


def test_theorem_5_1_toda_gini_action_and_kl_law(summary):
    t5 = summary["theorem_5_1"]
    assert t5["n_instances"] == 70
    assert t5["max_toda_isospec_err"] < 1e-10
    assert t5["max_toda_weight_err"] < 1e-10
    assert t5["max_toda_gini_action_rel_err"] < 1e-10
    assert t5["max_toda_kl_err"] < 1e-4
    assert t5["min_toda_tail_slack"] >= -1e-12
