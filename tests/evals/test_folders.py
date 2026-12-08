"""The eval server's folder list: a file read again on every request, so a
folder added from the command line or the page shows with no restart."""

from fastapi.testclient import TestClient

from fibsem.ai.evals.core import casebook, folders, runlog
from fibsem.ai.evals.core.serve import build_app
from tests.evals.test_runlog import _case, _result


def _run(tmp_path, name):
    case = _case(tmp_path / name)
    out = tmp_path / name / "runs" / "one"
    runlog.start(out, "run", name, [{"model": "opus"}], [case], 1)
    _result(out, case, "opus")
    return case


def test_add_list_and_remove_a_folder(tmp_path):
    listed = tmp_path / "folders.yaml"
    (tmp_path / "runs").mkdir()
    assert folders.add("runs", tmp_path / "runs", listed) == tmp_path / "runs"
    folders.add("runs", tmp_path / "runs", listed)  # twice: kept once
    assert folders.read(listed)["runs"] == [str(tmp_path / "runs")]
    for kind, path in [("runs", tmp_path / "nope"), ("other", tmp_path)]:
        try:
            folders.add(kind, path, listed)
        except folders.FolderError:
            continue
        raise AssertionError(f"{kind} {path} was added")
    folders.remove("runs", tmp_path / "runs", listed)
    assert folders.read(listed)["runs"] == []


def test_a_server_reads_folders_added_while_it_runs(tmp_path):
    _run(tmp_path, "a")
    _run(tmp_path, "b")
    listed = tmp_path / "folders.yaml"
    client = TestClient(build_app(tmp_path / "a" / "runs", folder_list=listed))
    assert len(client.get("/evals/all-runs").json()["runs"]) == 1
    added = client.post(
        "/evals/folders/add",
        json={"kind": "runs", "path": str(tmp_path / "b" / "runs")},
    ).json()
    assert [r["saved"] for r in added["runs"]] == [True, False]
    assert len(client.get("/evals/all-runs").json()["runs"]) == 2
    gone = client.post(
        "/evals/folders/add", json={"kind": "cases", "path": str(tmp_path / "nope")}
    )
    assert gone.status_code == 409
    client.post(
        "/evals/folders/remove",
        json={"kind": "runs", "path": str(tmp_path / "b" / "runs")},
    )
    assert len(client.get("/evals/all-runs").json()["runs"]) == 1


def test_the_same_case_id_in_two_folders_is_told_apart(tmp_path):
    _run(tmp_path, "a")
    _run(tmp_path, "b")
    roots = [tmp_path / "a" / "cases", tmp_path / "b" / "cases"]
    rows = casebook.listing(roots)
    assert [r["id"] for r in rows] == ["polish", "polish"]
    refs = [r["ref"] for r in rows]
    assert refs[0] != refs[1] and all(r.startswith("polish@") for r in refs)
    assert casebook.find(roots, refs[1]).path == roots[1] / "polish"
    assert casebook.find(roots, "polish").path == roots[0] / "polish"
    listed = tmp_path / "folders.yaml"
    for root in roots:
        folders.add("cases", root, listed)
    client = TestClient(build_app(None, folder_list=listed))
    assert [r["ref"] for r in client.get("/evals/cases").json()["cases"]] == refs
    assert client.get(f"/evals/cases/{refs[1]}").status_code == 200
    assert client.get("/evals/cases/polish@00000000").status_code == 404
