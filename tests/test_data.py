import pytest

from calibcascade.data import DatasetError, load_records

ROW = '{"id": %s, "text": "x", "slice_tag": "vi", "predicted_label": "a", "confidence": %s, "ground_truth": "a"}\n'


def test_jsonl_and_excel_csv_agree(tmp_path):
    j, c = tmp_path / "d.jsonl", tmp_path / "d.csv"
    j.write_text('{"id": 1, "text": "Hoàn tiền", "slice_tag": "vi", "predicted_label": "a", '
                 '"confidence": 0.9, "ground_truth": "b"}\n\n', encoding="utf-8")
    c.write_text("id,text,slice_tag,predicted_label,confidence,ground_truth\n"
                 "1,Hoàn tiền,vi,a,0.9,b\n", encoding="utf-8-sig")
    assert load_records(j) == load_records(c)
    assert load_records(c)[0].text == "Hoàn tiền"


def test_blank_slice_uses_default(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("id,slice_tag,predicted_label,confidence,ground_truth\n1,,a,0.9,a\n")
    assert load_records(f)[0].slice_tag == "default"


@pytest.mark.parametrize(
    "content,message",
    [(ROW % (1, 95), "line 1: confidence"),
     (ROW % (1, "NaN"), "line 1: confidence"),
     (ROW % (1, 0.9) + ROW % (1, 0.8), "line 2: duplicate id"),
     ("{oops\n", "invalid JSON"),
     ("\n", "no records")],
)
def test_bad_data_is_rejected_with_its_line(tmp_path, content, message):
    f = tmp_path / "d.jsonl"
    f.write_text(content)
    with pytest.raises(DatasetError, match=message):
        load_records(f)


def test_unknown_extension(tmp_path):
    with pytest.raises(DatasetError, match="unsupported"):
        load_records(tmp_path / "d.xlsx")
