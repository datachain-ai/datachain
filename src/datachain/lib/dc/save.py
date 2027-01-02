import hashlib
import os
import sys
from typing import TYPE_CHECKING, Any

from datachain.checkpoint import CheckpointStatus
from datachain.checkpoint_event import CheckpointEventType, CheckpointStepType
from datachain.dataset import DatasetDependency, create_dataset_full_name
from datachain.delta import delta_params_hash
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainParamsError

if TYPE_CHECKING:
    from .datachain import DataChain
    from .save_external import PreparedExternalSave


def save_dataset(
    owner: "DataChain",
    name: str,
    version: str | None,
    description: str | None,
    attrs: list[str] | None,
    update_version: str | None,
    kwargs: dict[str, Any],
    *,
    to: str | os.PathLike[str] | None = None,
    format: str | None = None,
) -> "DataChain":
    """Save a named version and record its checkpoint and delta state."""
    from .save_external import EXTERNAL_ONLY_SAVE_KWARGS, prepare_external_save

    external: PreparedExternalSave | None = None
    if to is not None:
        external = prepare_external_save(owner, to, format, kwargs)
    elif bad := kwargs.keys() & EXTERNAL_ONLY_SAVE_KWARGS:
        raise TypeError(f"save() got an unexpected keyword argument {min(bad)!r}")
    elif format is not None:
        raise DataChainParamsError("format requires 'to' to be specified")
    catalog = owner.session.catalog
    result = None
    namespace_name, project_name, name = catalog.get_full_dataset_name(
        name,
        namespace_name=owner._settings.namespace,
        project_name=owner._settings.project,
    )
    project = owner._get_or_create_project(namespace_name, project_name)

    chain_hash = None
    retry_attempt = None
    # Resolve all listings (including sub-queries in union/join) before hashing
    owner._query.resolve_all_listings(narrow=True)

    # Calculate hash including dataset name and job context to avoid conflicts
    base_hash = owner._query.hash()
    name_salt = f"{namespace_name}/{project_name}/{name}"
    if version is not None:
        name_salt += f"/{version}"
    ext_salt = external.checkpoint_salt if external else ""
    chain_hash = hashlib.sha256((base_hash + name_salt + ext_salt).encode()).hexdigest()
    result = owner._resolve_checkpoint(
        name,
        project,
        chain_hash,
        kwargs,
        is_external=external is not None,
    )
    if result:
        print(
            f"Reusing dataset '{result.name}@{result.version}' (skipping recompute)",
            file=sys.stderr,
        )

    params_hash = delta_params_hash(owner._query.delta_sources())

    def save_chain(
        chain: "DataChain",
        dependencies: list[DatasetDependency] | None = None,
    ) -> "DataChain":
        opts: dict[str, Any] = {
            "name": name,
            "version": version,
            "project": project,
            "description": description,
            "attrs": attrs,
            "update_version": update_version,
            "dependencies": dependencies,
            **kwargs,
        }
        if external is None:
            user_schema = chain.signals_schema.clone_without_sys_signals()
            saved_schema = owner.signals_schema
            if chain is not owner:
                saved_schema = (
                    SignalSchema(
                        {"sys": owner.signals_schema.values["sys"]} | user_schema.values
                    )
                    if "sys" in owner.signals_schema.values
                    else user_schema
                )
            saved = owner._evolve(
                query=chain._query.save(**opts, feature_schema=user_schema.serialize()),
                signal_schema=saved_schema,
            )
        else:
            saved = external.write(chain, **opts)

        assert saved.version is not None
        catalog.metastore.log_checkpoint_event(
            job_id=owner.job.id,
            event_type=CheckpointEventType.DATASET_SAVE_COMPLETED,
            step_type=CheckpointStepType.DATASET_SAVE,
            run_group_id=owner.job.run_group_id,
            dataset_name=create_dataset_full_name(
                namespace_name, project_name, name, saved.version
            ),
            checkpoint_hash=chain_hash,
            details={"delta_params_hash": params_hash}
            if params_hash is not None
            else None,
        )
        return saved

    if not result:
        retry_attempt = owner._start_delta_retry_attempt(
            f"{namespace_name}/{project_name}/{name}"
        )
        result = owner._handle_delta(
            name=name,
            project=project,
            save_fn=save_chain,
            retry_salt=retry_attempt.created_at.isoformat() if retry_attempt else "",
            matches_version=(
                external.matches_version
                if external is not None
                else lambda v: not v.is_external
            ),
        ) or save_chain(owner)

    if chain_hash is not None and owner._checkpoints_enabled:
        catalog.metastore.get_or_create_checkpoint(owner.job.id, chain_hash)
    if retry_attempt is not None:
        catalog.metastore.update_checkpoints(
            [retry_attempt.id], status=CheckpointStatus.DELETED
        )
    return result
