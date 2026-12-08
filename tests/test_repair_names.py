"""The repair tool rebuilds each CSV's name from the parameters stored in it and compares. Dry run by default."""

import shutil

import pytest

from anb.agents import ANBAgent
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.repair_names import apply_renames, check_folder, main
from anb.testbed import PressureSchedule, Testbed, TestbedConfig


def make_testbed(mu=0.0005, adaptive=True, detail=False, M=10, N=6):
    network = AdaptiveNetwork if adaptive else ErdosRenyiNetwork
    kwargs = {"link_prob": 0.5, **({"phi": 0.05} if adaptive else {})}
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2, mu=mu, n_beliefs=M), network, kwargs, n_agents=N, rho=1 / 3)
    return Testbed(spec, TestbedConfig(PressureSchedule(4, [(4, 6)]), window_len=2, recovery=3, detail=detail))


def misname(path, old="mu0.0005", new="mu0.001"):
    """Rename a CSV and its .npz (if any) so the name carries the wrong value, as the old sweep wrote them."""
    target = path.with_name(path.name.replace(old, new))
    path.rename(target)
    if path.with_suffix(".npz").exists():
        path.with_suffix(".npz").rename(target.with_suffix(".npz"))
    return target


@pytest.fixture
def folder(tmp_path):
    (path,) = make_testbed().save_ensemble([1], tmp_path)
    assert path.with_suffix(".npz").exists() and "mu0.0005" in path.name
    return tmp_path, path


def test_the_saved_csv_has_no_columns_of_the_removed_rules(folder):
    _, path = folder
    header = path.read_text().splitlines()[0].split(",")
    assert {"phi", "w_min", "rewire_until"} <= set(header)
    assert not {"tolerance", "floor", "cost"} & set(header)


def test_a_correctly_named_folder_reports_nothing(folder):
    tmp, _ = folder
    make_testbed(0.001).save_ensemble([1], tmp)
    assert check_folder(tmp) == []


def test_dry_run_reports_the_misnamed_pair_and_changes_nothing(folder, capsys):
    tmp, good = folder
    bad = misname(good)
    before = sorted(p.name for p in tmp.iterdir())
    (finding,) = check_folder(tmp)
    assert finding.path == bad and finding.expected == good and finding.status == "mismatch"
    assert finding.refused is None
    assert main([str(tmp)]) == 1
    out = capsys.readouterr().out
    assert bad.name in out and good.name in out and "dry run" in out.lower()
    assert sorted(p.name for p in tmp.iterdir()) == before


def test_rename_moves_the_csv_and_npz_together(folder):
    tmp, good = folder
    bad = misname(good)
    assert main([str(tmp), "--rename"]) == 0
    assert good.exists() and good.with_suffix(".npz").exists()
    assert not bad.exists() and not bad.with_suffix(".npz").exists()
    assert check_folder(tmp) == []


def test_a_static_run_without_npz_is_renamed_alone(tmp_path):
    (good,) = make_testbed(adaptive=False).save_ensemble([1], tmp_path)
    bad = misname(good)
    (finding,) = check_folder(tmp_path)
    assert finding.expected == good
    assert apply_renames([finding]) == []
    assert good.exists() and not bad.exists()


def test_detailed_files_in_the_subfolder_are_checked_too(tmp_path):
    (good,) = make_testbed(detail=True).save_ensemble([1], tmp_path)
    assert good.parent.name == "detailed" and good.name.endswith("_detailed.csv")
    bad = misname(good)
    (finding,) = check_folder(tmp_path)
    assert finding.path == bad and finding.expected == good
    assert main([str(tmp_path), "--rename"]) == 0
    assert good.exists() and good.with_suffix(".npz").exists()


def test_renaming_onto_an_existing_csv_is_refused_and_touches_neither_file(folder, capsys):
    tmp, good = folder
    bad = misname(good)
    shutil.copy(bad, good)  # the target CSV exists (a different run's content, in reality)
    before = {p.name: p.read_bytes() for p in tmp.iterdir()}
    (finding,) = [f for f in check_folder(tmp) if f.path == bad]
    assert "exists" in finding.refused
    assert main([str(tmp), "--rename"]) == 1
    assert "refus" in capsys.readouterr().out.lower()
    assert {p.name: p.read_bytes() for p in tmp.iterdir()} == before


def test_renaming_onto_an_existing_npz_is_refused_and_touches_neither_file(folder):
    tmp, good = folder
    bad = misname(good)
    good.with_suffix(".npz").write_bytes(b"other run")
    before = {p.name: p.read_bytes() for p in tmp.iterdir()}
    (finding,) = check_folder(tmp)
    assert "exists" in finding.refused
    assert len(apply_renames([finding])) == 1
    assert {p.name: p.read_bytes() for p in tmp.iterdir()} == before


def test_two_files_with_one_correct_name_are_both_refused(tmp_path):
    (good,) = make_testbed(adaptive=False).save_ensemble([1], tmp_path)
    a = misname(good)
    b = tmp_path / a.name.replace("_seed1", "_seed1_M10.00")  # a second misnamed copy of the same run
    shutil.copy(a, b)
    findings = check_folder(tmp_path)
    assert len(findings) == 2 and all(f.refused for f in findings)


def test_names_from_before_a_file_was_unparseable_or_unreadable_are_reported_not_renamed(tmp_path):
    (tmp_path / "notes.csv").write_text("t,id\n")
    (good,) = make_testbed(adaptive=False).save_ensemble([1], tmp_path)
    good.with_name(good.name.replace("seed1", "seed1_M3.00")).write_text("")  # parses, but the file is empty
    statuses = sorted(f.status for f in check_folder(tmp_path))
    assert statuses == ["unparseable", "unreadable"]
    assert good.exists()


def test_other_name_fields_are_kept_and_only_the_wrong_field_is_corrected(tmp_path):
    (good,) = make_testbed(adaptive=False, M=5).save_ensemble([1], tmp_path)
    assert "_M5.00" in good.name
    bad = misname(good)
    (finding,) = check_folder(tmp_path)
    assert finding.expected == good


def test_a_wrong_seed_in_the_name_is_reported(tmp_path):
    (good,) = make_testbed(adaptive=False).save_ensemble([1], tmp_path)
    bad = good.rename(good.with_name(good.name.replace("seed1", "seed2")))
    (finding,) = check_folder(tmp_path)
    assert finding.path == bad and finding.expected == good


def test_main_on_a_clean_folder_exits_zero(folder, capsys):
    tmp, _ = folder
    assert main([str(tmp)]) == 0
