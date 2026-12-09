"""Config models for the optional extra affine maps and the ResNet A-fit data."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# Names reserved for the two base maps every run fits.
RESERVED_MAP_NAMES = ("ls", "ortho")

A_FIT_MAX_IMAGES = 2000


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CondMap(_Spec):
    """Map projected from LS onto condition number ``cond_target``."""

    type: Literal["cond"]
    cond_target: float


class RandomMap(_Spec):
    """Seeded Gaussian map, a negative control."""

    type: Literal["random"]
    seed: int = 0


class IdentityMap(_Spec):
    """The identity, for models with matching widths."""

    type: Literal["identity"]


type ExtraMapSpec = Annotated[
    CondMap | RandomMap | IdentityMap, Field(discriminator="type")
]


type ExtraMapSpecs = dict[str, ExtraMapSpec]


def parse_extra_maps(raw: object) -> ExtraMapSpecs:
    """Validate an ``extra_maps`` config block: names and per-type keys."""
    specs: ExtraMapSpecs = TypeAdapter(ExtraMapSpecs).validate_python(raw or {})
    for name in specs:
        if name in RESERVED_MAP_NAMES:
            raise ValueError(f"extra map name {name!r} is reserved for the base maps")
        # Names end up in filenames and metric keys.
        if not name.replace("_", "").isalnum():
            raise ValueError(f"extra map name {name!r} must be alphanumeric")
    return specs


def dump_extra_maps(specs: ExtraMapSpecs) -> dict[str, dict[str, object]]:
    """JSON form with only the keys the config set, so hashes of it are stable."""
    return {name: spec.model_dump(exclude_unset=True) for name, spec in specs.items()}


class AFitSpec(_Spec):
    """A staged multi-class ImageNet train sample as A-fit data."""

    mode: Literal["multiclass"] = "multiclass"
    num_images: int = A_FIT_MAX_IMAGES
    max_per_class: int = 4
    seed: int = 0
