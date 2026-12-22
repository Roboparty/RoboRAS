"""按清单里的 schema 字段选择契约，做结构校验和跨字段检查。"""

from __future__ import annotations
from ras.core.compat import schema_id as _schema_id

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMA_BASE = "https://roboparty.ai/rp-real2sim2real/"

# 清单 schema 字段 -> schema 文件
KINDS = {
    'ras/case/1': "case.schema.json",
    'ras/scene-package/1': "scene-package.schema.json",
    'ras/robot-package/1': "robot-package.schema.json",
    'ras/dataset-manifest/1': "dataset-manifest.schema.json",
    'ras/policy-package/1': "policy-package.schema.json",
    'ras/lock/1': "lock.schema.json",
}


@dataclass
class ValidationReport:
    path: str
    schema: str | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "schema": self.schema, "ok": self.ok,
                "errors": self.errors, "warnings": self.warnings}


def _schema_text(name: str) -> str:
    return resources.files('ras.core').joinpath("schemas", name).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _registry() -> Registry:
    resources_ = []
    for name in ["common.schema.json", *KINDS.values()]:
        contents = json.loads(_schema_text(name))
        resources_.append((SCHEMA_BASE + name, Resource.from_contents(contents)))
    return Registry().with_resources(resources_)


def _validator(schema_id: str) -> Draft202012Validator:
    schema = json.loads(_schema_text(KINDS[schema_id]))
    return Draft202012Validator(schema, registry=_registry())


def load_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256(path: str | Path) -> str:
    """下游 upstream[].manifest_sha256 引用的就是清单文件本身的哈希。"""
    return sha256_file(Path(path))


def _referenced_paths(doc: dict[str, Any]) -> list[str]:
    """收集参数里以相对路径引用的文件，用来核对是否都登记在 files[]。"""
    found: list[str] = []

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif isinstance(node, str) and key in {"file", "collision_file", "validation_report"}:
            found.append(node)

    walk(doc.get("parameters", {}))
    walk(doc.get("status", {}))
    for v in (doc.get("parameters", {}).get("control", {}).get("per_arm_model", {}) or {}).values():
        found.append(v)
    for v in (doc.get("parameters", {}).get("attachments", {}) or {}).values():
        found.append(v)
    return found


def _semantic_checks(doc: dict[str, Any], report: ValidationReport, root: Path | None) -> None:
    schema = _schema_id(doc.get("schema"))
    from ras.robots.registry import get_robot, MODEL_ADAPTERS
    identities = []
    if isinstance(doc.get('robot'), str):
        identities.append(doc['robot'])
    elif isinstance(doc.get('robot'), dict) and doc['robot'].get('name'):
        identities.append(doc['robot']['name'])
    elif isinstance(doc.get('robot'), dict) and doc['robot'].get('model'):
        model = doc['robot']['model']
        if model not in MODEL_ADAPTERS:
            identities.append(model)
    for name in identities:
        try:
            get_robot(name)
        except ValueError as error:
            report.errors.append(str(error))
    files = doc.get("files") or []
    registered = {f["path"] for f in files if isinstance(f, dict) and "path" in f}

    if schema == 'ras/robot-package/1':
        status = doc.get("status", {})
        if not status.get("accepted", False):
            report.warnings.append("accepted=false：数据生成端默认拒绝加载，需显式 --allow-unaccepted 并写入数据集清单")
        if status.get("deployed") and not status.get("accepted") and not status.get("release_status"):
            report.errors.append("deployed=true 但 accepted=false，且没有 release_status 说明例外放行")
        import math
        def close(a, b):
            return all(abs(x-y) <= 1e-6 for ar, br in zip(a, b) for x, y in zip(ar, br))
        def multiply(a, b):
            return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
        def rigid(value, label):
            R = [row[:3] for row in value[:3]]
            identity = [[float(i == j) for j in range(3)] for i in range(3)]
            det = (R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])
                   -R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])
                   +R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0]))
            if (not all(math.isfinite(x) for row in value for x in row)
                    or not close([value[3]], [[0, 0, 0, 1]])
                    or not close(multiply(list(zip(*R)), R), identity)
                    or not math.isclose(det, 1., abs_tol=1e-6)):
                report.errors.append('非刚体安装变换：' + label)
            return value
        entries = {f['path']: f for f in files}
        for camera, geometry in doc.get('parameters', {}).get('wrist_geometry', {}).items():
            mount = rigid(geometry['T_parent_camera_cv'], camera)
            optical = rigid(geometry['T_housing_camera_cv'], camera + '/optical')
            shell = rigid(geometry['housing']['T_parent_mesh'], camera + '/housing')
            rigid(geometry['connector']['T_parent_mesh'], camera + '/connector')
            if not close(multiply(shell, optical), mount):
                report.errors.append('外壳与光心变换不同步：' + camera)
            for part in ('housing', 'connector'):
                mesh = geometry[part]
                if Path(mesh['file']).suffix.lower() not in ('.stl', '.obj', '.glb'):
                    report.errors.append('腕部网格需为 STL/OBJ/GLB：' + mesh['file'])
                if mesh.get('collision_file'):
                    if Path(mesh['collision_file']).suffix.lower() not in ('.stl', '.obj', '.glb'):
                        report.errors.append('碰撞网格需为 STL/OBJ/GLB：' + mesh['collision_file'])
                    if entries.get(mesh['collision_file'], {}).get('sha256') != mesh['collision_sha256']:
                        report.errors.append('碰撞网格与 files[] 的 sha256 不符：' + mesh['collision_file'])
                if entries.get(mesh['file'], {}).get('sha256') != mesh['sha256']:
                    report.errors.append('腕部网格与 files[] 的 sha256 不符：' + mesh['file'])
        for ref in _referenced_paths(doc):
            if ref not in registered:
                report.errors.append(f"参数引用了未登记在 files[] 的文件：{ref}")

    if schema == 'ras/scene-package/1':
        entry = doc.get("entry")
        if entry and entry not in registered:
            report.errors.append(f"entry 未登记在 files[]：{entry}")

    if schema == 'ras/dataset-manifest/1':
        layout = doc.get("layout", {})
        eps = doc.get("episodes", {})
        if eps.get("attempted") is not None and eps.get("count", 0) > eps["attempted"]:
            report.errors.append("episodes.count 大于 attempted")
        if eps.get("status") == "incomplete":
            report.warnings.append("数据集 incomplete：训练前需约定是否只用已验收子集")
        kinds = {u.get("kind") for u in doc.get("upstream", [])}
        if "robot" not in kinds:
            report.errors.append("数据集 upstream 缺少 robot 包")
        if doc.get("allow_unaccepted_robot"):
            report.warnings.append("该数据集用了 accepted=false 的机器人包")
        if not layout.get("dims"):
            report.errors.append("layout.dims 为空")

    if schema == 'ras/policy-package/1':
        kinds = {u.get("kind") for u in doc.get("upstream", [])}
        if "dataset" not in kinds:
            report.errors.append("策略包 upstream 缺少 dataset")
        for ev in doc.get("evaluations", []) or []:
            if ev.get("success", 0) > ev.get("episodes", 0):
                report.errors.append(f"测评 {ev.get('setting')} 成功数大于总数")

    if root is not None:
        for f in files:
            p = root / f["path"]
            if not p.is_file():
                report.errors.append(f"文件不存在：{f['path']}")
                continue
            actual = sha256_file(p)
            if actual != f["sha256"]:
                report.errors.append(f"sha256 不符：{f['path']} 清单 {f['sha256'][:12]} 实际 {actual[:12]}")


def validate_manifest(path: str | Path, check_files: bool = False) -> ValidationReport:
    path = Path(path)
    doc = load_manifest(path)
    schema_id = _schema_id(doc.get("schema")) if isinstance(doc, dict) else None
    report = ValidationReport(path=str(path), schema=schema_id)
    if schema_id not in KINDS:
        report.errors.append(f"未知 schema：{schema_id!r}，可选 {sorted(KINDS)}")
        return report
    for err in sorted(_validator(schema_id).iter_errors(doc), key=lambda e: list(e.absolute_path)):
        loc = "/".join(str(p) for p in err.absolute_path) or "<root>"
        report.errors.append(f"{loc}: {err.message}")
    if report.ok:
        _semantic_checks(doc, report, path.parent if check_files else None)
        if schema_id == 'ras/case/1':
            from .cases import semantic_checks
            semantic_checks(doc, report, path)
    return report


def check_lock(path: str | Path, manifests: dict[str, Path] | None = None) -> ValidationReport:
    """校验 lock；若给出 产物键->清单路径，再核对清单哈希与 lock 一致。"""
    report = validate_manifest(path)
    if not report.ok:
        return report
    doc = load_manifest(path)
    declared = set(doc.get("artifacts", {}))
    for step in doc.get("steps", []) or []:
        if step["repo"] not in doc["repos"]:
            report.errors.append(f"步骤 {step['name']} 引用了未锁定的仓库 {step['repo']}")
        for key in step["consumes"] + step["produces"]:
            if key not in declared:
                report.errors.append(f"步骤 {step['name']} 引用了未声明的产物 {key}")
    for key, mpath in (manifests or {}).items():
        art = doc["artifacts"].get(key)
        if art is None:
            report.errors.append(f"lock 中没有产物 {key}")
            continue
        actual = manifest_sha256(mpath)
        if actual != art["manifest_sha256"]:
            report.errors.append(f"产物 {key} 清单哈希不符：lock {art['manifest_sha256'][:12]} 实际 {actual[:12]}")
    return report
