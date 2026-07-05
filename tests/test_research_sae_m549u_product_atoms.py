import numpy as np

from scripts.research_sae_m549u_encode_jsonl import (
    signed_coordinate_product_atoms,
)


def test_signed_coordinate_product_atoms() -> None:
    vector = np.asarray([0.25, -0.5, 0.0, 0.125], dtype=np.float32)

    atom_ids, atom_weights, atom_sources = signed_coordinate_product_atoms(
        vector,
        active_dims=3,
        scale=2.0,
        source=1,
    )

    assert atom_ids == [3, 0, 6]
    assert atom_weights == [1.0, 0.5, 0.25]
    assert atom_sources == [1, 1, 1]
