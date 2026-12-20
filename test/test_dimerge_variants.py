"""Offline regression tests for the RCV1 driver. No dataset downloads."""

import json
import sys

import numpy as np
import pytest
from scipy import sparse

from baselines import run_dimerge_co_variants as variants


@pytest.mark.parametrize("requested", ["all", "SCC-Dhillon,NBVD,SpectralCC"])
def test_sparse_run_skips_dense_methods(monkeypatch, tmp_path, capsys, requested):
    x = sparse.eye(8, format="csr")
    labels = np.arange(8) % 2
    monkeypatch.setattr(variants, "load_rcv1", lambda subset: (x, labels))
    monkeypatch.setattr(variants, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["variants", "--dataset", "rcv1", "--methods", requested, "--seeds", "6"],
    )
    called = []

    def record(self, data, seed):
        assert data is x
        called.append(self.atom_fn)
        return labels, 0.0

    monkeypatch.setattr(variants.DiMergeCo, "run", record)
    variants.main()
    assert called == [variants.atom_scc_dhillon, variants.atom_spectralcc]
    output = json.loads((tmp_path / "rcv1_train_dimerge_co_variants.json").read_text())
    assert [r["atom"] for r in output["results"]] == ["SCC-Dhillon", "SpectralCC"]
    assert "NBVD" in capsys.readouterr().err


def test_no_sparse_method_fails_before_fetch(monkeypatch):
    monkeypatch.setattr(
        variants, "load_rcv1", lambda *_: pytest.fail("unexpected download")
    )
    monkeypatch.setattr(
        sys, "argv", ["variants", "--dataset", "rcv1", "--methods", "ONM3F,FNMF"]
    )
    with pytest.raises(SystemExit, match="2"):
        variants.main()


def test_sparse_direct_call_refuses_dense_atom_before_partitioning(monkeypatch):
    monkeypatch.setattr(
        variants, "random_split", lambda *_: pytest.fail("unexpected partition")
    )
    with pytest.raises(ValueError, match="sparse"):
        variants.DiMergeCo(variants.atom_nbvd, k=2).run(sparse.eye(4, format="csr"))


def test_seed_reproducible_across_runs_and_distinct_between_blocks():
    def collect(seed):
        used = []

        def record(block, k, seed):
            used.append(seed)
            return np.arange(block.shape[0]) % k

        variants.DiMergeCo(record, k=2, t_p=2).run(np.eye(8), seed=seed)
        return used

    seeds = collect(3)
    assert seeds == collect(3)
    assert len(set(seeds)) == 8
    assert set(seeds).isdisjoint(collect(4))


@pytest.mark.parametrize("method", ["NBVD", "ONM3F", "ONMTF", "PNMTF", "FNMF"])
def test_dense_atom_rejects_sparse_input_before_loading_dependencies(method):
    with pytest.raises(ValueError, match="sparse"):
        variants.ATOM_METHODS[method]["fn"](sparse.eye(4, format="csr"), k=2)


@pytest.mark.parametrize("atom", [variants.atom_scc_dhillon, variants.atom_spectralcc])
def test_sparse_atoms_keep_rng_local(atom):
    x = sparse.csr_matrix(np.random.default_rng(3).uniform(1, 10, (10, 8)))
    state = np.random.get_state()
    try:
        np.random.seed(7)
        result = atom(x, k=3, seed=42)
        assert np.random.random() == np.random.RandomState(7).random()
        np.random.seed(8)
        np.testing.assert_array_equal(result, atom(x, k=3, seed=42))
    finally:
        np.random.set_state(state)
