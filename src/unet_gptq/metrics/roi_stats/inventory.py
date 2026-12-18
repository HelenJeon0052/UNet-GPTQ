"""Stream original files, including every validation H5, without a GPU."""
from pathlib import Path
from collections import Counter
import h5py

from .common import check, load, read_csv, sha, M0, PROTOCOL, token, write_json


def inventory(d, out):
    data = load(d/"targets.json")
    check(sha(d/"targets.json") == (d/"targets.sha256").read_text().split()[0]
          and sha(d/"files.csv") == data["inventory"] and sha(M0) == data["manifest"],
          "targets, inventory or M0 mismatch")
    volumes = [v for v in load(M0)["volumes"] if v["split"] == "val"]
    files = read_csv(d/"files.csv")
    by_hash = {v["sha256"]:i for i,v in enumerate(volumes)}
    observed, evidence = set(), []
    for row in files:
        path = Path(row["path"])
        if not path.is_file():
            raise FileNotFoundError("missing inventory file " + token(row["sha256"]))
        st = path.stat()
        check(st.st_size == int(row["bytes"]) and sha(path) == row["sha256"],
              "inventory hash mismatch " + token(row["sha256"]))
        if path.suffix == ".h5":
            i = by_hash[row["sha256"]]
            check(i not in observed, "duplicate H5")
            observed.add(i)
            v = volumes[i]
            rec = load(d/"audit"/f"h5-{i}.json")
            with h5py.File(path, "r") as h:
                check(list(h["kspace"].shape) == v["kspace_shape"] == rec["shape"]
                      and list(h["reconstruction_rss"].shape) == rec["rss"] ==
                      [v["kspace_shape"][0], *v["recon_shape"]] and h["kspace"].dtype.kind == "c"
                      and rec["sha256"] == v["sha256"] and Path(rec["path"]) == path
                      and v["sampling"] == "fully_sampled", "H5 shape or provenance mismatch")
            check([s["slice"] for s in rec["slices"]] == list(range(rec["shape"][0]))
                  and all(s["rss_relative_l2"] < .01 and s["ky"] == v["encoding_ky"]
                          and s["scale"] > 0 for s in rec["slices"]), "prior orientation QA")
        evidence.append(dict(key=token(str(path)), kind=path.suffix, sha256=row["sha256"],
                             size=st.st_size, mtime_ns=st.st_mtime_ns))
    check(len(observed) == len(volumes) == 33 and {M0, PROTOCOL}.issubset(
        {Path(x["path"]) for x in files}), "incomplete inventory")
    write_json(out/"inventory.json", dict(files=evidence, frozen=sha(d/"targets.json"),
                                           types=Counter(r["kind"] for r in evidence)))


if __name__ == "__main__":
    import sys
    d,out = map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=False)
    inventory(d,out)
    print("All inventory SHA-256 and H5 structures verified.")
