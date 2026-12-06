"""Edits must change exactly the expected bytes and nothing else."""
from pathlib import Path

import pytest

from wb import WorkbenchError, describe, insert_layer, remove_layer, rename_layer, set_arg

FIX = Path(__file__).parent / "fixtures"
MODEL = (FIX / "model.py").read_text(encoding="utf-8")
SEQ = (FIX / "seqnet.py").read_text(encoding="utf-8")


def swap(code: str, *pairs: tuple[str, str]) -> str:
    """Expected result: the original with each `old` line replaced by `new` (each must exist once)."""
    for old, new in pairs:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code


def kinds(result, kind):
    return [n.text for n in result.notes if n.kind == kind]


# --------------------------------------------------------------------------- set_arg


def test_out_channels_ripples_into_fc1_and_comments():
    r = set_arg(MODEL, "conv2", "out_channels", "64")
    assert r.new_code == swap(
        MODEL,
        ("nn.Conv2d(16, 32, kernel_size=3)", "nn.Conv2d(16, 64, kernel_size=3)"),
        ("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(64 * 6 * 6, 10)"),
        ("# [32, 12, 12]", "# [64, 12, 12]"),
        ("# [32, 6, 6]", "# [64, 6, 6]"),
        ("# [1152]", "# [2304]"),
    )
    assert kinds(r, "ripple") == ["fc1.in_features: 32 * 6 * 6 → 64 * 6 * 6  (its input is now [2304])"]
    assert kinds(r, "warning") == []
    assert r.changed_lines() == [10, 12, 17, 18, 19]
    assert r.trace.total_params == 160 + (16 * 64 * 9 + 64) + (2304 * 10 + 10)


def test_kernel_size_changes_spatial_factors():
    r = set_arg(MODEL, "conv2", "kernel_size", "5")
    assert r.new_code == swap(
        MODEL,
        ("nn.Conv2d(16, 32, kernel_size=3)", "nn.Conv2d(16, 32, kernel_size=5)"),
        ("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(32 * 5 * 5, 10)"),
        ("# [32, 12, 12]", "# [32, 10, 10]"),
        ("# [32, 6, 6]", "# [32, 5, 5]"),
        ("# [1152]", "# [800]"),
    )


def test_padding_change_ripples_through_two_pools():
    r = set_arg(MODEL, "conv1", "padding", "0")
    assert "nn.Conv2d(1, 16, kernel_size=3, padding=0)" in r.new_code
    assert "nn.Linear(32 * 5 * 5, 10)" in r.new_code
    assert "# [16, 26, 26]" in r.new_code and "# [16, 13, 13]" in r.new_code


def test_channel_change_ripples_into_next_conv():
    r = set_arg(MODEL, "conv1", "out_channels", "24")
    assert r.new_code == swap(
        MODEL,
        ("nn.Conv2d(1, 16, kernel_size=3, padding=1)", "nn.Conv2d(1, 24, kernel_size=3, padding=1)"),
        ("nn.Conv2d(16, 32, kernel_size=3)", "nn.Conv2d(24, 32, kernel_size=3)"),
        ("# [16, 28, 28]", "# [24, 28, 28]"),
        ("# [16, 14, 14]", "# [24, 14, 14]"),
    )
    assert kinds(r, "ripple") == ["conv2.in_channels: 16 → 24  (its input is now [24, 14, 14])"]


def test_missing_argument_is_added_as_keyword():
    r = set_arg(MODEL, "conv2", "stride", "2")
    assert "nn.Conv2d(16, 32, kernel_size=3, stride=2)" in r.new_code
    assert "nn.Linear(32 * 3 * 3, 10)" in r.new_code


def test_tuple_value():
    r = set_arg(MODEL, "conv2", "kernel_size", "(5, 3)")
    assert "nn.Conv2d(16, 32, kernel_size=(5, 3))" in r.new_code
    assert "# [32, 10, 12]" in r.new_code
    assert "nn.Linear(32 * 5 * 6, 10)" in r.new_code


def test_out_features_updates_output_comment():
    r = set_arg(MODEL, "fc1", "out_features", "26")
    assert r.new_code == swap(
        MODEL,
        ("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(32 * 6 * 6, 26)"),
        ("x = self.fc1(x)            # [10]", "x = self.fc1(x)            # [26]"),
    )


def test_user_set_in_size_is_kept_and_warned_not_reverted():
    r = set_arg(MODEL, "conv2", "in_channels", "20")
    assert "nn.Conv2d(20, 32, kernel_size=3)" in r.new_code
    assert kinds(r, "ripple") == []
    [w] = kinds(r, "warning")
    assert "conv2.in_channels is 20 but its input has 16" in w


def test_unwritable_expression_is_left_alone_with_a_warning():
    code = MODEL.replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(FLAT, 10)").replace(
        "class Net", "FLAT = 32 * 6 * 6\n\n\nclass Net")
    r = set_arg(code, "conv2", "out_channels", "64")
    assert "nn.Linear(FLAT, 10)" in r.new_code
    [w] = kinds(r, "warning")
    assert "fc1.in_features is 1152 but its input has 2304" in w and "`FLAT` is not a plain number" in w


def test_same_value_is_a_no_op():
    r = set_arg(MODEL, "conv2", "out_channels", "32")
    assert not r.changed and r.new_code == MODEL


def test_impossible_shape_is_reported_not_raised():
    r = set_arg(MODEL, "conv2", "kernel_size", "20")
    assert "kernel_size=20" in r.new_code
    assert any("the model fails" in w for w in kinds(r, "warning"))


@pytest.mark.parametrize("path,param,value,msg", [
    ("conv9", "out_channels", "8", "no layer 'conv9'"),
    ("conv2", "channels", "8", "Conv2d has no parameter 'channels'"),
    ("conv2", "out_channels", "64)", "not a Python expression"),
])
def test_bad_requests_raise_clear_errors(path, param, value, msg):
    with pytest.raises(WorkbenchError, match=msg):
        set_arg(MODEL, path, param, value)


# --------------------------------------------------------------------------- insert


def test_insert_batchnorm_wraps_nested_call():
    r = insert_layer(MODEL, "conv1", "BatchNorm2d")
    assert r.new_code == swap(
        MODEL,
        ("        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)\n",
         "        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)\n"
         "        self.bn1 = nn.BatchNorm2d(16)\n"),
        ("x = F.relu(self.conv1(x))", "x = F.relu(self.bn1(self.conv1(x)))"),
    )
    assert describe(r.new_code)["error"] is None


def test_insert_linear_adds_aligned_forward_line():
    r = insert_layer(MODEL, "fc1", "Linear", {"out_features": "10"})
    assert r.new_code == swap(
        MODEL,
        ("        self.fc1 = nn.Linear(32 * 6 * 6, 10)\n",
         "        self.fc1 = nn.Linear(32 * 6 * 6, 10)\n"
         "        self.fc2 = nn.Linear(10, 10)\n"),
        ("        x = self.fc1(x)            # [10]\n",
         "        x = self.fc1(x)            # [10]\n"
         "        x = self.fc2(x)            # [10]\n"),
    )


def test_insert_conv_with_new_width_ripples_downstream():
    r = insert_layer(MODEL, "conv2", "Conv2d", {"out_channels": "48"})
    assert "self.conv3 = nn.Conv2d(32, 48, kernel_size=3, padding=1)" in r.new_code
    assert "x = F.relu(self.conv3(self.conv2(x)))" in r.new_code
    assert "nn.Linear(48 * 6 * 6, 10)" in r.new_code
    assert "# [48, 12, 12]" in r.new_code


def test_insert_needs_required_args():
    with pytest.raises(WorkbenchError, match="needs"):
        insert_layer(MODEL, "conv1", "Embedding")


def test_insert_unknown_type():
    with pytest.raises(WorkbenchError, match="no layer called"):
        insert_layer(MODEL, "conv1", "Conv9d")


# --------------------------------------------------------------------------- remove / rename


def test_remove_deletes_both_lines():
    r = remove_layer(MODEL, "dropout")
    assert r.new_code == MODEL.replace("        self.dropout = nn.Dropout(0.25)\n", "").replace(
        "        x = self.dropout(x)\n", "")


def test_remove_nested_call_unwraps():
    with_bn = insert_layer(MODEL, "conv1", "BatchNorm2d").new_code
    assert remove_layer(with_bn, "bn1").new_code == MODEL


def test_insert_then_remove_round_trips_exactly():
    added = insert_layer(MODEL, "fc1", "Linear", {"out_features": "10"}).new_code
    assert remove_layer(added, "fc2").new_code == MODEL


def test_remove_conv_ripples():
    r = remove_layer(MODEL, "conv2")
    assert "self.conv2" not in r.new_code
    assert "x = F.relu(x)" in r.new_code
    assert "nn.Linear(16 * 7 * 7, 10)" in r.new_code


def test_rename_everywhere():
    r = rename_layer(MODEL, "fc1", "head")
    assert r.new_code == MODEL.replace("self.fc1", "self.head")
    assert any("checkpoints" in w for w in kinds(r, "warning"))


def test_rename_collision():
    with pytest.raises(WorkbenchError, match="already exists"):
        rename_layer(MODEL, "fc1", "conv1")


# --------------------------------------------------------------------------- Sequential


def test_sequential_layers_are_found():
    d = describe(SEQ)
    paths = [l["path"] for l in d["layers"]]
    assert paths[:3] == ["features", "features.0", "features.1"]
    assert d["output_shape"] == [10] and d["error"] is None


def test_sequential_channel_ripple():
    r = set_arg(SEQ, "features.0", "out_channels", "12")
    assert r.new_code == swap(SEQ, ("nn.Conv2d(1, 8, 3, padding=1)", "nn.Conv2d(1, 12, 3, padding=1)"),
                              ("nn.Conv2d(8, 16, 3, padding=1)", "nn.Conv2d(12, 16, 3, padding=1)"))


def test_sequential_flatten_ripple_and_comment():
    r = set_arg(SEQ, "features.3", "out_channels", "32")
    assert "nn.Linear(32 * 7 * 7, 10)" in r.new_code
    assert "x = self.features(x)  # [32, 7, 7]" in r.new_code


def test_sequential_insert_and_remove_keep_layout():
    r = insert_layer(SEQ, "features.0", "BatchNorm2d")
    assert "            nn.Conv2d(1, 8, 3, padding=1),\n            nn.BatchNorm2d(8),\n" in r.new_code
    assert remove_layer(r.new_code, "features.1").new_code == SEQ


def test_sequential_insert_after_last_item():
    r = insert_layer(SEQ, "classifier.1", "Dropout")
    assert "            nn.Linear(16 * 7 * 7, 10),\n            nn.Dropout(),\n        )" in r.new_code
    assert remove_layer(r.new_code, "classifier.2").new_code == SEQ


# --------------------------------------------------------------------------- byte fidelity


def test_crlf_file_stays_crlf():
    crlf = MODEL.replace("\n", "\r\n")
    r = set_arg(crlf, "conv2", "out_channels", "64")
    assert r.new_code == set_arg(MODEL, "conv2", "out_channels", "64").new_code.replace("\n", "\r\n")
    r2 = insert_layer(crlf, "fc1", "Linear", {"out_features": "10"})
    assert "\n" not in r2.new_code.replace("\r\n", "")


def test_tabs_and_odd_spacing_survive():
    odd = MODEL.replace("    ", "\t").replace("nn.Conv2d(16, 32, kernel_size=3)",
                                                 "nn.Conv2d( 16,32 ,kernel_size = 3 )  # keep me")
    r = set_arg(odd, "conv2", "out_channels", "64")
    assert "nn.Conv2d( 16,64 ,kernel_size = 3 )  # keep me" in r.new_code
    assert r.new_code.count("\t") == odd.count("\t")


# --------------------------------------------------------------------------- move


from wb import move_layer  # noqa: E402


def test_move_named_layer_moves_init_and_forward_lines():
    r = move_layer(MODEL, "dropout", "fc1")
    lines = r.new_code.splitlines()
    init = [l.strip() for l in lines if l.strip().startswith("self.") and "=" in l]
    assert init == ["self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)",
                    "self.conv2 = nn.Conv2d(16, 32, kernel_size=3)",
                    "self.fc1 = nn.Linear(32 * 6 * 6, 10)",
                    "self.dropout = nn.Dropout(0.25)"]
    fwd = [l.split("#")[0].strip() for l in lines if l.strip().startswith("x = self.")]
    assert fwd == ["x = self.fc1(x)", "x = self.dropout(x)"]
    assert kinds(r, "edit") == ["moved dropout = nn.Dropout(0.25) after fc1"]
    assert move_layer(r.new_code, "dropout", "conv2").new_code != MODEL  # dropout was its own line
    assert describe(r.new_code)["error"] is None


def test_move_batchnorm_ripples_its_width():
    with_bn = insert_layer(MODEL, "conv1", "BatchNorm2d").new_code
    r = move_layer(with_bn, "bn1", "conv2")
    assert "self.bn1 = nn.BatchNorm2d(32)" in r.new_code
    assert "x = F.relu(self.bn1(self.conv2(x)))" in r.new_code
    assert "x = F.relu(self.conv1(x))" in r.new_code
    assert kinds(r, "ripple") == ["bn1.num_features: 16 → 32  (its input is now [32, 12, 12])"]
    back = move_layer(r.new_code, "bn1", "conv1")
    assert back.new_code == with_bn


def test_move_inside_sequential_reorders_values_only():
    r = move_layer(SEQ, "features.2", "features.3")
    assert r.new_code == swap(SEQ, ("            nn.MaxPool2d(2),\n            nn.Conv2d(8, 16, 3, padding=1),\n",
                                    "            nn.Conv2d(8, 16, 3, padding=1),\n            nn.MaxPool2d(2),\n"))
    assert move_layer(r.new_code, "features.3", "features.1").new_code == SEQ
    first = move_layer(SEQ, "features.0", "features.5")
    # the first conv now runs last and receives 16 channels: the ripple rewrites its in_channels
    assert first.new_code.index("nn.ReLU(),") < first.new_code.index("nn.Conv2d(16, 8, 3, padding=1)")
    assert any(n.startswith("features.5.in_channels: 1 → 16") for n in kinds(first, "ripple"))


def test_move_errors():
    with pytest.raises(WorkbenchError, match="after itself"):
        move_layer(MODEL, "fc1", "fc1")
    with pytest.raises(WorkbenchError, match="within it"):
        move_layer(SEQ, "features.0", "classifier.0")
