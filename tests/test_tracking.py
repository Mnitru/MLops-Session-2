from mlproject.tracking import data_hash, flatten, git_sha


def test_flatten_nested_parameters():
    assert flatten({"model": {"max_depth": 6}}) == {"model.max_depth": 6}


def test_flatten_keeps_top_level_and_deep_keys():
    cfg = {"seed": 42, "data": {"test_size": 0.2}, "a": {"b": {"c": 1}}}
    assert flatten(cfg) == {"seed": 42, "data.test_size": 0.2, "a.b.c": 1}


def test_data_hash_reads_dvc_pointer(tmp_path):
    data = tmp_path / "credit.csv"
    data.write_text("a,b\n1,2\n")
    md5 = "0123456789abcdef0123456789abcdef"
    pointer = f"outs:\n- md5: {md5}\n  size: 8\n  path: credit.csv\n"
    (tmp_path / "credit.csv.dvc").write_text(pointer)
    assert data_hash(str(data)) == md5


def test_data_hash_falls_back_to_file_md5(tmp_path):
    data = tmp_path / "credit.csv"
    data.write_text("a,b\n1,2\n")
    assert len(data_hash(str(data))) == 32


def test_git_sha_returns_a_string():
    assert isinstance(git_sha(), str) and git_sha()
