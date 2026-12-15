"""Assembly of a SAAMR hierarchy from a flat, per-atom description (import)"""

from typing import Any, Callable, Hashable, Iterable, Mapping, Optional
from dataclasses import dataclass, field

import numpy as np

from ...geometry.shapes import PointCloud
from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.composite import CompositePrimitive
from ...mupr.primitives.root import RootPrimitive
from ...mupr.primitives.roles import PrimitiveRole
from ...mupr.primitives.simple.atomic import AtomicPrimitive

from .metadata import LevelData
from .traverse import traverse_and_validate_saamr_levels

# GG: FLAG:DEV the strategy here is to convert a flat, per-atom
# description of a SAAMR heirarchy into a MuPT representation
# following the design principle:
#   primitives should never store information for other resolutions

#region Flat atoms class
@dataclass(frozen=True)
class SAAMRAtomEntry:
    """
    One imported atom, with the data reported for it split by SAAMR level

    Keys tell residues and segments apart during assembly only, then are discarded; so (unlike
    anything stored on Primitives) they may hold indices, e.g. residue numbers or insertion codes

    Parameters
    ----------
    atom : AtomicPrimitive
        The atom, already labelled with its name
    segment_key : Hashable
        Identifies the atom's segment
    residue_key : Hashable
        Identifies the atom's residue, within its segment
    segment : LevelData
        What the atom's segment should own; must agree across all its atoms
    residue : LevelData
        What the atom's residue should own; must agree across all its atoms
    """
    atom: AtomicPrimitive
    segment_key: Hashable
    residue_key: Hashable
    segment: LevelData
    residue: LevelData

#region Helpers
def _agreed_level_data(
    entries: list[SAAMRAtomEntry],
    level_data_of: Callable[[SAAMRAtomEntry], LevelData],
    level: str,
    key: Hashable,
) -> LevelData:
    """The level data all of a group's entries report, raising if any disagree"""
    level_data = level_data_of(entries[0])
    for entry in entries[1:]:
        if level_data_of(entry) != level_data:
            raise ValueError(
                f"Atoms of {level} {key!r} disagree on its data: {level_data} vs {level_data_of(entry)}"
            )
    return level_data

def _point_cloud_of(atoms: Iterable[AtomicPrimitive]) -> Optional[PointCloud]:
    """PointCloud of the centroids of some atoms, if every one has a shape"""
    atoms = list(atoms)
    if not all(atom.shape is not None for atom in atoms):
        return None
    return PointCloud(positions=np.vstack([atom.shape.centroid for atom in atoms]))


#region Main
def assemble_saamr_hierarchy(
    entries: Iterable[SAAMRAtomEntry],
    label: Optional[Hashable] = RootPrimitive.DEFAULT_LABEL,
) -> RootPrimitive:
    """
    Build a SAAMR hierarchy (universe -> segment -> residue -> particle) from per-atom entries,
    creating each residue and segment exactly once

    1) atoms are grouped by segment key, then by residue key, in order of first appearance
    2) every entry of a group must report the same level data for that group
    3) each residue and segment is built once, from its group's level data, with a PointCloud
       shape of its atoms' centroids (if every atom has a shape); atoms get the PARTICLE role
    4) the segments are wrapped in a UNIVERSE root, which is validated

    Parameters
    ----------
    entries : Iterable[SAAMRAtomEntry]
        One entry per atom
    label : Hashable, optional
        A label for the universe Primitive

    Returns
    -------
    universe : RootPrimitive
        The universe Primitive of the SAAMR hierarchy

    Raises
    ------
    ValueError
        If there are no entries, or the entries of a residue or segment disagree on its data
    """
    ## 1) group atoms by segment, then by residue
    # builds {segment : { residue : [atoms] } }
    segment_groups: dict[Hashable, dict[Hashable, list[SAAMRAtomEntry]]] = {}
    for entry in entries:
        if entry.segment_key not in segment_groups:
            segment_groups[entry.segment_key] = {}  # first atom of a new segment
        residue_groups = segment_groups[entry.segment_key]

        if entry.residue_key not in residue_groups:
            residue_groups[entry.residue_key] = []  # first atom of a new residue
        residue_groups[entry.residue_key].append(entry)

    if not segment_groups:
        raise ValueError("Cannot assemble a SAAMR hierarchy from no atoms")

    # build heirarchy from flat atom list
    segments: list[CompositePrimitive] = []
    for segment_key, residue_groups in segment_groups.items():

        residues: list[CompositePrimitive] = []
        for residue_key, residue_entries in residue_groups.items():

            # unwrap SAAMRAtomEntries
            atoms = [entry.atom for entry in residue_entries]
            for atom in atoms:
                atom.role = PrimitiveRole.PARTICLE

            # add residue containing child atoms
            residue = CompositePrimitive(
                children=atoms, 
                shape=_point_cloud_of(atoms), ## GG: FLAG:REVIEW what sort of coordinates should residues get?
                role=PrimitiveRole.RESIDUE
            )

            # check residue level argeement
            # GG: FLAG:REVIEW necessary?
            _agreed_level_data(residue_entries, lambda entry: entry.residue, "residue", residue_key).apply_to(residue)

            # append to list for segment ownership
            residues.append(residue)

        # unwrap segments
        segment_entries = [entry for residue_entries in residue_groups.values() for entry in residue_entries]
        
        # add segment containing child residues
        segment = CompositePrimitive(
            children=residues,
            shape=_point_cloud_of(entry.atom for entry in segment_entries), ## GG: FLAG:REVIEW what sort of coordinates should segments get?
            role=PrimitiveRole.SEGMENT,
        )
        # check segment level argeement
        # GG: FLAG:REVIEW necessary?
        _agreed_level_data(segment_entries, lambda entry: entry.segment, "segment", segment_key).apply_to(segment)
        segments.append(segment)

    ## 4) wrap in a universe, and check the result
    universe = RootPrimitive(children=segments, label=label, role=PrimitiveRole.UNIVERSE)
    traverse_and_validate_saamr_levels(universe)

    return universe