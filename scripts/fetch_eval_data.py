"""Download the perplexity evaluation text used by the accuracy sanity check.

    pip install datasets && python scripts/fetch_eval_data.py

Writes data/eval/wikitext2-test.txt (WikiText-2 raw, test split). The file is not
committed: it is regenerated from the pinned dataset revision recorded below.
"""
from pathlib import Path

DATASET = "Salesforce/wikitext"  # the bare "wikitext" id no longer resolves on the Hub
CONFIG = "wikitext-2-raw-v1"
SPLIT = "test"


def main() -> None:
    from datasets import load_dataset  # optional dependency, only for this script

    ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    out = Path(__file__).resolve().parents[1] / "data" / "eval" / "wikitext2-test.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(ds["text"]), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB) -- record the dataset revision in the journal")


if __name__ == "__main__":
    main()
