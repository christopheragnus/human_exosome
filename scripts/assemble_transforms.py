"""Invoke the pinned upstream assembler with an existing transformation library."""

import sys
from pathlib import Path

if __name__ == "__main__":
    checkout, schema, dest, *crosslinks = map(Path, sys.argv[1:])
    sys.path.insert(0, str(checkout / "scripts"))
    from run_on_pdbs import read_subunits_info, run_combfold

    run_combfold(
        str(dest / "representatives"),
        read_subunits_info(str(schema)),
        str(dest / "transformations"),
        str(crosslinks[0]) if crosslinks else None,
        str(dest),
    )
    if not (dest / "assembled_results/output_clustered_0.pdb").is_file():
        log = dest / "representatives/output.log"
        if log.exists() and "Overall time" in log.read_text():
            sys.exit(3)  # Finished search with zero complete assemblies.
        raise RuntimeError("Assembler failed before completing its search")
