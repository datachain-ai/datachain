from importlib.metadata import version

from packaging.version import Version

try:
    datasets_version = version("datasets")
    if Version(datasets_version) < Version("4.0.0"):
        raise ImportError(
            f"datachain requires 'datasets>=4.0.0' but version {datasets_version} "
            "is installed."
        )
    from datasets import (
        Array2D,
        Array3D,
        Array4D,
        Array5D,
        Audio,
        ClassLabel,
        Dataset,
        DatasetDict,
        Image,
        IterableDataset,
        IterableDatasetDict,
        List,
        Value,
        load_dataset,
    )
    from datasets.features.features import Features, string_to_arrow
    from datasets.features.image import image_to_bytes

except ImportError as exc:
    raise ImportError(
        f"Missing dependencies for huggingface datasets: {exc}\n"
        "To install run:\n\n"
        "  pip install 'datachain[hf]'\n"
    ) from exc

from datetime import datetime
from io import BytesIO
from typing import TYPE_CHECKING, Any, TypeAlias, get_args, get_origin

import PIL
import pyarrow as pa

from datachain.lib.arrow import arrow_type_mapper
from datachain.lib.data_model import (
    DataModel,
    DataType,
    dict_to_data_model,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.udf import Generator
from datachain.lib.utils import normalize_col_names
from datachain.progress import tqdm

if TYPE_CHECKING:
    from pydantic import BaseModel


HFDatasetType: TypeAlias = (
    str | DatasetDict | Dataset | IterableDatasetDict | IterableDataset
)


class HFClassLabel(DataModel):
    string: str
    integer: int

    def read(self):
        return self.integer


class HFImage(DataModel):
    img: bytes

    def read(self):
        return PIL.Image.open(BytesIO(self.img))


class HFAudio(DataModel):
    array: list[float]
    sampling_rate: int


class HFGenerator(Generator):
    def __init__(
        self,
        ds: HFDatasetType,
        output_schema: type["BaseModel"],
        limit: int = 0,
        *args,
        split_name: str = "",
        **kwargs,
    ):
        """
        Generator for chain from Hugging Face datasets.

        Parameters:

            ds : Path or name of the dataset to read from Hugging Face Hub,
                or an instance of `datasets.Dataset`-like object.
            limit : Limit the number of items to read from the HF dataset.
                    Defaults to 0 (no limit).
            output_schema : Pydantic model for validation.
            split_name : Field of `output_schema` that gets the split name, if any.
        """
        super().__init__()
        self.ds = ds
        self.output_schema = output_schema
        self.limit = limit
        self.split_name = split_name
        self.args = args
        self.kwargs = kwargs

    def setup(self):
        self.ds_dict = stream_splits(self.ds, *self.args, **self.kwargs)

    def process(self, split: str = ""):
        desc = "Parsed Hugging Face dataset"
        ds = self.ds_dict[split]
        if self.limit > 0:
            ds = ds.take(self.limit)
        if split:
            desc += f" split '{split}'"
        model_fields = self.output_schema._model_fields_by_aliases()  # type: ignore[attr-defined]
        with tqdm(desc=desc, unit=" rows", leave=False) as pbar:
            for row in ds:
                output_dict = {}
                if self.split_name:
                    output_dict[self.split_name] = split
                for name, feat in ds.features.items():
                    normalized_name, info = model_fields[name]
                    anno = info.annotation
                    output_dict[normalized_name] = convert_feature(
                        row[name], feat, anno
                    )
                row = self.output_schema(**output_dict)
                if self.output is not None and len(self.output.values) == 1:
                    # A single output signal takes its value, not the whole row.
                    ((name, signal_type),) = self.output.values.items()
                    if type(row) is not signal_type:
                        row = getattr(row, name)
                yield row
                pbar.update(1)


def stream_splits(ds: HFDatasetType, *args, **kwargs):
    if isinstance(ds, str):
        ds = load_dataset(ds, *args, **kwargs)
    if isinstance(ds, (DatasetDict, IterableDatasetDict)):
        return ds
    return {"": ds}


def convert_feature(val: Any, feat: Any, anno: Any) -> Any:  # noqa: PLR0911
    if val is None:
        return None
    if isinstance(feat, (Value, Array2D, Array3D, Array4D, Array5D)):
        return val
    if isinstance(feat, List):
        if val is None or isinstance(feat.feature, Value):
            return val
        item_anno = _list_item_type(anno)
        return [convert_feature(v, feat.feature, item_anno) for v in val]
    if isinstance(feat, ClassLabel):
        if HFClassLabel not in (anno, *get_args(anno)):
            return val
        return HFClassLabel(string=feat.names[val], integer=val)
    if isinstance(feat, dict):
        return _convert_dict_feature(val, feat, anno)
    if isinstance(feat, Image):
        if isinstance(val, dict):
            return HFImage(img=val["bytes"])
        return HFImage(img=image_to_bytes(val))
    if isinstance(feat, Audio):
        if HFAudio not in (anno, *get_args(anno)):
            return val
        return _decode_hf_audio(val, feat)


def _convert_dict_feature(val: dict[str, Any], feat: dict[str, Any], anno: Any) -> Any:
    model = _generated_model(anno)
    if model is None:
        return val
    sdict = {}
    if hasattr(model, "_model_fields_by_aliases"):
        model_fields = model._model_fields_by_aliases()
        for sname, item in val.items():
            norm_name, info = model_fields[sname]
            sdict[norm_name] = convert_feature(item, feat[sname], info.annotation)
        return model(**sdict)
    mfields = model.model_fields
    norm_by_orig = {
        orig: norm for norm, orig in normalize_col_names(list(feat.keys())).items()
    }
    for sname, item in val.items():
        if sname not in feat:
            continue
        if sname in mfields:
            norm_name = sname
        elif (mapped := norm_by_orig.get(sname)) is not None and mapped in mfields:
            norm_name = mapped
        else:
            continue
        info = mfields[norm_name]
        sdict[norm_name] = convert_feature(item, feat[sname], info.annotation)
    return model(**sdict)


def _decode_audio_bytes(raw: bytes) -> HFAudio:
    try:
        import soundfile as sf

        arr, sr = sf.read(BytesIO(raw), dtype="float32", always_2d=False)
        if getattr(arr, "ndim", 1) > 1:
            arr = arr.mean(axis=1)
        return HFAudio(array=arr.tolist(), sampling_rate=int(sr))
    except ImportError:
        pass

    import struct
    import wave

    with wave.open(BytesIO(raw), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in frames]
    elif sampwidth == 2:
        count = len(frames) // 2
        samples = [s / 32768.0 for s in struct.unpack(f"<{count}h", frames)]
    elif sampwidth == 4:
        count = len(frames) // 4
        samples = [s / 2147483648.0 for s in struct.unpack(f"<{count}i", frames)]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    if nchannels > 1:
        samples = [
            sum(samples[i : i + nchannels]) / nchannels
            for i in range(0, len(samples), nchannels)
        ]
    return HFAudio(array=samples, sampling_rate=int(framerate))


def _decode_hf_audio(val: Any, feat: Audio) -> HFAudio:
    if isinstance(val, dict) and "array" in val and "sampling_rate" in val:
        arr = val["array"]
        return HFAudio(
            array=arr.tolist() if hasattr(arr, "tolist") else list(arr),
            sampling_rate=int(val["sampling_rate"]),
        )
    decoded = val
    if isinstance(val, dict):
        raw_bytes = val.get("bytes")
        try:
            decoded = feat.decode_example(val)
        except (ImportError, RuntimeError):
            if isinstance(raw_bytes, (bytes, bytearray)):
                return _decode_audio_bytes(bytes(raw_bytes))
            raise
    if isinstance(decoded, dict) and "array" in decoded and "sampling_rate" in decoded:
        arr = decoded["array"]
        return HFAudio(
            array=arr.tolist() if hasattr(arr, "tolist") else list(arr),
            sampling_rate=int(decoded["sampling_rate"]),
        )
    if hasattr(decoded, "get_all_samples"):
        samples = decoded.get_all_samples()
        data = samples.data
        if getattr(data, "ndim", 1) > 1:
            data = data[0] if data.shape[0] == 1 else data.mean(dim=0)
        return HFAudio(
            array=data.tolist(),
            sampling_rate=int(samples.sample_rate),
        )
    raise TypeError(f"Unsupported Hugging Face Audio value: {type(val)!r}")


def _generated_model(anno: Any) -> Any:
    """Return the model for a dict feature, if a Pydantic model is requested.

    Other requested types, such as `dict`, take the raw dict.
    """
    types = (anno, *get_args(anno))
    if (
        model := next(
            (t for t in types if hasattr(t, "_model_fields_by_aliases")), None
        )
    ) is not None:
        return model
    inner, _ = unwrap_optional(anno)
    return ModelStore.to_pydantic(inner)


def _list_item_type(anno: Any) -> Any:
    """Return X for list[X], also when the list is optional."""
    return next(
        (
            args[0]
            for t in (anno, *get_args(anno))
            if get_origin(t) is list and (args := get_args(t))
        ),
        Any,
    )


def get_output_schema(
    features: Features,
    *,
    schema: pa.Schema | None = None,
    external: bool = False,
) -> tuple[dict[str, DataType], dict[str, str]]:
    """
    Generate UDF output schema from Hugging Face datasets features. It normalizes the
    column names and returns a mapping of normalized names to original names along with
    the data types.
    """
    fields_dict = {}
    normalized_names = normalize_col_names(list(features.keys()))
    # List of tuple(str, str) for HF dataset feature names, (normalized, original)
    new_feature_names = list(normalized_names.items())
    for idx, feat in enumerate(features.items()):
        name, val = feat
        arrow_field = (
            schema.field(name)
            if schema is not None and schema.get_field_index(name) >= 0
            else None
        )
        fields_dict[new_feature_names[idx][0]] = _feature_to_chain_type(
            name, val, arrow_field=arrow_field, external=external
        )
    return fields_dict, normalized_names


def _feature_to_chain_type(  # noqa: PLR0911
    name: str,
    val: Any,
    *,
    arrow_field: pa.Field | None = None,
    external: bool = False,
) -> DataType:
    if isinstance(val, Value):
        return arrow_type_mapper(val.pa_type, external=external)
    if isinstance(val, ClassLabel):
        return HFClassLabel
    if isinstance(val, dict):
        struct_type = (
            arrow_field.type
            if arrow_field is not None and pa.types.is_struct(arrow_field.type)
            else None
        )
        sequence_dict = {}
        for sname, sval in val.items():
            child_field = (
                struct_type.field(sname)
                if struct_type is not None and struct_type.get_field_index(sname) >= 0
                else None
            )
            dtype = _feature_to_chain_type(
                sname, sval, arrow_field=child_field, external=external
            )
            if external and (child_field is None or child_field.nullable):
                dtype = dtype | None  # type: ignore[operator, assignment]
            sequence_dict[sname] = dtype  # type: ignore[valid-type]
        model = dict_to_data_model(
            f"HFDataModel_{name}", sequence_dict, optional=not external
        )  # type: ignore[arg-type]
        if external:
            DataModel.register(model)
        return model
    if isinstance(val, List):
        value_field = (
            arrow_field.type.value_field
            if arrow_field is not None
            and (
                pa.types.is_list(arrow_field.type)
                or pa.types.is_large_list(arrow_field.type)
                or pa.types.is_fixed_size_list(arrow_field.type)
            )
            else None
        )
        item_type = _feature_to_chain_type(
            name, val.feature, arrow_field=value_field, external=external
        )
        if (
            external
            and value_field is not None
            and value_field.nullable
            and item_type in (int, float, str, bool, bytes, datetime)
        ):
            item_type = item_type | None  # type: ignore[operator, assignment]
        return list[item_type]  # type: ignore[valid-type,return-value]
    if isinstance(val, Array2D):
        dtype = arrow_type_mapper(string_to_arrow(val.dtype))
        return list[list[dtype]]  # type: ignore[valid-type]
    if isinstance(val, Array3D):
        dtype = arrow_type_mapper(string_to_arrow(val.dtype))
        return list[list[list[dtype]]]  # type: ignore[valid-type]
    if isinstance(val, Array4D):
        dtype = arrow_type_mapper(string_to_arrow(val.dtype))
        return list[list[list[list[dtype]]]]  # type: ignore[valid-type]
    if isinstance(val, Array5D):
        dtype = arrow_type_mapper(string_to_arrow(val.dtype))
        return list[list[list[list[list[dtype]]]]]  # type: ignore[valid-type]
    if isinstance(val, Image):
        return HFImage
    if isinstance(val, Audio):
        return HFAudio
    raise TypeError(f"Unknown huggingface datasets type {type(val)}")


def schema_from_arrow(schema: "pa.Schema"):
    return Features.from_arrow_schema(schema)
