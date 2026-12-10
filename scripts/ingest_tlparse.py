"""
Ingest post-grad FX graphs from CI tlparse artifacts.

Downloads tlparse artifacts from a GitHub Actions run, loads the
inductor_post_grad_graph_*.txt files as GraphModules, runs the capture
hook's partitioning on each, and merges the resulting regions into the
canonical repro set.

Usage:
    # Download and ingest from a specific run:
    python scripts/ingest_tlparse.py --run-id 25956360525 --suite torchbench

    # Ingest from already-downloaded tlparse dir:
    python scripts/ingest_tlparse.py --tlparse-dir /tmp/tb_tlparse3 --suite torchbench

    # Just list what's available in a run:
    python scripts/ingest_tlparse.py --run-id 25956360525 --list-only
"""
import argparse
import ast
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from saved_graph_replay import symbolic_retrace  # noqa: E402


def download_tlparse(run_id: int, suite: str | None, output_dir: Path) -> Path:
    """Download tlparse artifacts from a GitHub Actions run."""
    pattern = "tlparse-*"
    if suite:
        pattern = f"tlparse-*{suite}*"

    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gh", "run", "download", str(run_id),
        "--repo", "pytorch/pytorch",
        "--pattern", pattern,
        "--dir", str(output_dir),
    ]
    print(f"Downloading: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return output_dir


def find_post_grad_graphs(tlparse_dir: Path) -> list[Path]:
    """Find all inductor_post_grad_graph_*.txt files."""
    return sorted(tlparse_dir.rglob("inductor_post_grad_graph_*.txt"))


def find_fx_graph_runnables(tlparse_dir: Path) -> list[Path]:
    """Find all fx_graph_runnable_*.txt files."""
    return sorted(tlparse_dir.rglob("fx_graph_runnable_*.txt"))


def find_matching_post_grad_graph(runnable_path: Path) -> Path | None:
    """Return the next post-grad trace emitted after a runnable."""
    match = re.fullmatch(r"fx_graph_runnable_(\d+)\.txt", runnable_path.name)
    if match is None:
        return None
    event_id = int(match.group(1))
    later_runnables = []
    for path in runnable_path.parent.glob("fx_graph_runnable_*.txt"):
        runnable_match = re.fullmatch(r"fx_graph_runnable_(\d+)\.txt", path.name)
        if runnable_match is not None and int(runnable_match.group(1)) > event_id:
            later_runnables.append(int(runnable_match.group(1)))
    next_runnable = min(later_runnables) if later_runnables else None
    candidates = []
    for candidate in runnable_path.parent.glob("inductor_post_grad_graph_*.txt"):
        candidate_match = re.fullmatch(
            r"inductor_post_grad_graph_(\d+)\.txt", candidate.name
        )
        if candidate_match is not None and int(candidate_match.group(1)) > event_id:
            candidates.append((int(candidate_match.group(1)), candidate))
    if not candidates:
        return None
    candidate_id, candidate = min(candidates)
    return candidate if next_runnable is None or candidate_id < next_runnable else None


def _evaluate_int_expression(expr: str, bindings: dict[str, int]) -> int:
    from fractions import Fraction

    def evaluate(node):
        if isinstance(node, ast.Name):
            if node.id not in bindings:
                raise ValueError(f"unbound symbol {node.id!r} in {expr!r}")
            return bindings[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return Fraction(left, right)
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                return left**right
        if isinstance(node, ast.Call):
            values = [evaluate(arg) for arg in node.args]
            if isinstance(node.func, ast.Name):
                if node.func.id in {"FloorDiv", "CleanDiv"} and len(values) == 2:
                    return values[0] // values[1]
                if node.func.id in {"PythonMod", "Mod"} and len(values) == 2:
                    return values[0] % values[1]
                if node.func.id == "IntTrueDiv" and len(values) == 2:
                    return Fraction(values[0]) / Fraction(values[1])
                if node.func.id == "CeilToInt" and len(values) == 1:
                    return math.ceil(values[0])
            if isinstance(node.func, ast.Name) and node.func.id in {"Max", "max"}:
                return max(values)
            if isinstance(node.func, ast.Name) and node.func.id in {"Min", "min"}:
                return min(values)
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"
                and node.func.attr in {"ceil", "floor"}
            ):
                return getattr(math, node.func.attr)(*values)
        from input_codec import _eval_dim

        return _eval_dim(ast.unparse(node), bindings)

    try:
        value = evaluate(ast.parse(expr, mode="eval").body)
    except ZeroDivisionError:
        raise ValueError(f"zero divisor in InputWriter expression: {expr!r}") from None
    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    if not isinstance(value, int):
        raise ValueError(f"InputWriter expression is not integral: {expr!r}")
    return value


def infer_model_name(graph_path: Path) -> str:
    """Infer model name from the tlparse directory structure."""
    # Path looks like: tlparse-...-test-inductor_torchbench_perf-4-6-.../  -_0_0_0/  file.txt
    parts = str(graph_path).split("/")
    for part in parts:
        if "tlparse-" in part:
            # Extract suite and model info from directory name
            # e.g. tlparse-runattempt1-test-inductor_torchbench_perf_cuda_h100-1-9-...
            return part.split("_76")[0].replace("tlparse-runattempt1-test-", "")
    return "unknown"


def _parse_input_shapes_from_reader(content: str):
    """Parse concrete input specs from reader calls in load_args.

    Lines look like:
        reader.tensor(buf0, (32, 3, 3, 3), is_leaf=True)  # primals_1
        reader.tensor(buf2, (), dtype=torch.int64, is_leaf=True)  # primals_3
    """
    import torch

    tree = ast.parse(content)
    lines = content.splitlines()
    calls = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "reader"
            and node.func.attr
            in {"const", "generator", "opaque", "symint", "tensor", "unsupported"}
        ),
        key=lambda node: (node.lineno, node.col_offset),
    )

    def keyword(call: ast.Call, name: str):
        return next((item.value for item in call.keywords if item.arg == name), None)

    def input_name(call: ast.Call) -> str | None:
        comment = lines[call.end_lineno - 1].partition("#")[2].strip()
        match = re.match(r"\w+", comment)
        return match.group(0) if match else None

    def reader_call(node: ast.AST, name: str) -> ast.Call | None:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return None
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != "reader":
            return None
        return node if node.func.attr == name else None

    def parse_storage_device(node: ast.AST) -> str:
        if not isinstance(node, ast.Call) or ast.unparse(node.func) not in {
            "device",
            "torch.device",
        }:
            raise ValueError(f"unsupported reader storage device: {ast.unparse(node)}")
        device_type_node = next(
            (item.value for item in node.keywords if item.arg == "type"),
            node.args[0] if node.args else None,
        )
        index_node = next(
            (item.value for item in node.keywords if item.arg == "index"),
            node.args[1] if len(node.args) > 1 else None,
        )
        device_type = ast.literal_eval(device_type_node)
        index = ast.literal_eval(index_node) if index_node is not None else None
        if not isinstance(device_type, str) or not isinstance(index, (int, type(None))):
            raise ValueError(f"unsupported reader storage device: {ast.unparse(node)}")
        return f"{device_type}:{index}" if index is not None else device_type

    bindings = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, int) and not isinstance(value, bool):
                bindings[node.targets[0].id] = value

    storage_devices = {}
    storage_capacities = {}
    load_args_nodes = (
        node
        for statement in tree.body
        if isinstance(statement, ast.FunctionDef) and statement.name == "load_args"
        for node in ast.walk(statement)
    )
    for node in load_args_nodes:
        if (
            not isinstance(node, ast.Assign)
            or len(node.targets) != 1
            or not isinstance(node.targets[0], ast.Name)
        ):
            continue
        storage_call = reader_call(node.value, "storage")
        if storage_call is None:
            continue
        capacity = keyword(storage_call, "nbytes")
        if capacity is None and len(storage_call.args) >= 2:
            capacity = storage_call.args[2] if len(storage_call.args) >= 3 else storage_call.args[1]
        if capacity is not None:
            storage_capacities[node.targets[0].id] = ast.unparse(capacity)
        device_node = keyword(storage_call, "device")
        if device_node is not None:
            storage_devices[node.targets[0].id] = parse_storage_device(device_node)
    for call in calls:
        if call.func.attr != "symint" or not call.args:
            continue
        expr_node = keyword(call, "expr")
        if isinstance(expr_node, ast.Constant) and isinstance(expr_node.value, str):
            value = ast.literal_eval(call.args[0])
            if value is not None:
                bindings[expr_node.value] = int(value)

    def parse_int(value: str) -> int:
        return _evaluate_int_expression(value.strip(), bindings)

    def parse_dims(node: ast.AST) -> tuple[int, ...]:
        if not isinstance(node, (ast.List, ast.Tuple)):
            raise ValueError(f"reader dimensions must be a sequence: {ast.unparse(node)}")
        return tuple(parse_int(ast.unparse(dim)) for dim in node.elts)

    inputs = []
    for call in calls:
        if call.func.attr == "symint":
            if not call.args:
                raise ValueError("reader.symint requires a value argument")
            raw_value = ast.literal_eval(call.args[0])
            value = int(raw_value) if raw_value is not None else None
            expr_node = keyword(call, "expr")
            expr = (
                expr_node.value
                if isinstance(expr_node, ast.Constant)
                and isinstance(expr_node.value, str)
                else None
            )
            if value is None and expr is not None:
                # Some writers omit the value even though the expression's
                # symbols are bound (module-level `sN = ...` or other inputs).
                try:
                    value = _evaluate_int_expression(expr, bindings)
                except (SyntaxError, TypeError, ValueError):
                    pass
            if expr is not None and re.fullmatch(r"-?\d+", expr.strip()):
                # A SymInt specialized to a constant (expr='992') traces as a
                # plain int, so the captured placeholder is a scalar.
                inputs.append({"kind": "scalar", "name": input_name(call),
                               "value": int(expr)})
                continue
            spec = {"kind": "symint", "name": input_name(call), "value": value}
            if expr is not None:
                spec["symbolic_expr"] = expr
            inputs.append(spec)
            continue

        if call.func.attr == "generator":
            if len(call.args) < 2:
                raise ValueError("reader.generator requires device type and index")
            inputs.append({
                "kind": "generator",
                "name": input_name(call),
                "device_type": str(ast.literal_eval(call.args[0])),
                "device_index": int(ast.literal_eval(call.args[1]) or 0),
            })
            continue
        if call.func.attr == "const":
            if not call.args:
                raise ValueError("reader.const requires a literal argument")
            try:
                value = ast.literal_eval(call.args[0])
            except (ValueError, TypeError):
                raise ValueError("reader.const requires a literal argument") from None
            name = input_name(call)
            if isinstance(value, str):
                name = name or value
                value = None
            inputs.append({
                "kind": "scalar",
                "name": name,
                "value": value,
            })
            continue
        if call.func.attr in {"opaque", "unsupported"}:
            inputs.append({
                "kind": "unsupported",
                "name": input_name(call),
                "reader_kind": call.func.attr,
            })
            continue

        if len(call.args) < 2:
            raise ValueError("reader.tensor requires storage and shape arguments")
        stride_node = call.args[2] if len(call.args) > 2 else keyword(call, "stride")
        dtype_node = keyword(call, "dtype")
        dtype_name = ast.unparse(dtype_node) if dtype_node is not None else "torch.float32"
        if not dtype_name.startswith("torch."):
            raise ValueError(f"unsupported reader dtype expression: {dtype_name}")
        dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"unsupported reader dtype: {dtype_name}")
        offset_node = keyword(call, "storage_offset")
        offset_expr = ast.unparse(offset_node) if offset_node is not None else "0"
        storage_key = ast.unparse(call.args[0])
        spec = {
            "kind": "tensor",
            "name": input_name(call),
            "shape": parse_dims(call.args[1]),
            "dtype": dtype,
            "stride": parse_dims(stride_node) if stride_node is not None else None,
            "device": storage_devices.get(storage_key),
            "storage_offset": parse_int(offset_expr),
            "storage_key": storage_key,
        }
        if storage_key in storage_capacities:
            spec["storage_nbytes"] = parse_int(storage_capacities[storage_key])
            capacity_expr = storage_capacities[storage_key]
            if any(isinstance(node, ast.Name) for node in ast.walk(ast.parse(capacity_expr, mode="eval"))):
                spec["storage_nbytes_expr"] = capacity_expr
        if offset_node is not None and any(
            isinstance(node, ast.Name) for node in ast.walk(offset_node)
        ):
            spec["symbolic_storage_offset"] = offset_expr
        inputs.append(spec)

    if inputs:
        inputs[0]["_symbol_bindings"] = bindings
    return _assign_alias_groups(inputs)


def _assign_alias_groups(input_specs):
    storage_counts = {}
    for spec in input_specs:
        storage_key = spec.get("storage_key")
        if storage_key:
            storage_counts[storage_key] = storage_counts.get(storage_key, 0) + 1
    alias_groups = {
        key: index
        for index, key in enumerate(
            sorted(key for key, count in storage_counts.items() if count > 1)
        )
    }
    for spec in input_specs:
        storage_key = spec.get("storage_key")
        if storage_key:
            spec.pop("alias_group", None)
        if storage_key in alias_groups:
            spec["alias_group"] = alias_groups[storage_key]
    return input_specs


def _merge_input_specs(reader_specs, annotation_specs):
    if not reader_specs:
        return annotation_specs
    if not annotation_specs:
        return reader_specs
    reader_by_name = {
        spec.get("name"): spec for spec in reader_specs if spec.get("name")
    }
    if len(reader_by_name) != len(reader_specs):
        if len(reader_specs) != len(annotation_specs):
            raise ValueError(
                "reader inputs do not match the annotated forward signature"
            )
        pairs = list(zip(annotation_specs, reader_specs))
    else:
        pairs = list(
            (annotation, reader_by_name.get(annotation.get("name")))
            for annotation in annotation_specs
        )

    bindings = dict(reader_specs[0].get("_symbol_bindings", {}))
    for annotation, reader in pairs:
        if reader is None:
            continue
        expr = annotation.get("symbolic_expr")
        if (
            isinstance(expr, str)
            and re.fullmatch(r"[A-Za-z_]\w*", expr)
            and reader.get("value") is not None
        ):
            bindings[expr] = float(reader["value"]) if reader.get("kind") == "symfloat" else int(reader["value"])
        for item in annotation.get("symbolic_dims", []):
            symbol = item["symbol"]
            if re.fullmatch(r"[A-Za-z_]\w*", symbol):
                bindings[symbol] = int(reader["shape"][int(item["dim"])])

    def resolve_expr(expr: str) -> int:
        return _evaluate_int_expression(expr, bindings)

    merged = []
    for annotation, reader in pairs:
        if reader is None:
            raise ValueError(
                f"reader has no input for annotated parameter {annotation.get('name')!r}"
            )
        if reader.get("kind") == "unsupported":
            raise ValueError(
                f"reader cannot reconstruct {reader.get('reader_kind')} input "
                f"{annotation.get('name')!r}"
            )
        if annotation.get("kind") != reader.get("kind") and not (
            annotation.get("kind") == "scalar" and reader.get("kind") in {"generator", "symint"}
            or annotation.get("kind") == "symint" and reader.get("kind") == "symfloat"
        ):
            raise ValueError(
                f"reader input kind does not match annotation for {annotation.get('name')!r}"
            )
        spec = dict(reader)
        spec["name"] = annotation.get("name")
        if spec.get("kind") == "tensor":
            if annotation.get("dtype") is not None and (
                str(spec.get("dtype")).removeprefix("torch.")
                != str(annotation["dtype"]).removeprefix("torch.")
            ):
                raise ValueError(
                    f"reader dtype does not match annotation for {spec['name']!r}"
                )
            symbolic_dims = {
                int(item["dim"]): item["symbol"]
                for item in annotation.get("symbolic_dims", [])
            }
            for index, actual in enumerate(spec["shape"]):
                expected = (
                    resolve_expr(symbolic_dims[index])
                    if index in symbolic_dims
                    else int(annotation["shape"][index])
                )
                if int(actual) != expected:
                    raise ValueError(
                        f"reader shape does not match annotation for {spec['name']!r}"
                    )
            if spec.get("stride") is None and annotation.get("stride") is not None:
                stride = list(annotation["stride"])
                for item in annotation.get("symbolic_stride_dims", []):
                    stride[int(item["dim"])] = resolve_expr(item["expr"])
                spec["stride"] = tuple(stride)
            if annotation.get("device"):
                spec["device"] = annotation["device"]
        for key in (
            "symbolic_expr",
            "symbolic_dims",
            "symbolic_stride_dims",
            "symbolic_storage_offset",
        ):
            if key in annotation:
                spec[key] = annotation[key]
        merged.append(spec)

    merged[0]["_symbol_bindings"] = bindings
    return _assign_alias_groups(merged)


def _parse_input_shapes_from_annotations(content: str):
    """Parse input tensor shapes/dtypes from forward signature annotations.

    Annotations look like:
        primals_1: "f32[768, 768][768, 1]cuda:0"
        primals_2: "i64[1, 512][512, 1]cuda:0"
    """
    import re
    import torch

    dtype_map = {
        'f32': torch.float32,
        'f16': torch.float16,
        'bf16': torch.bfloat16,
        'i64': torch.int64,
        'i32': torch.int32,
        'i16': torch.int16,
        'i8': torch.int8,
        'u8': torch.uint8,
        'b8': torch.bool,
        'f64': torch.float64,
        'c64': torch.complex64,
        'c128': torch.complex128,
    }

    # Match the forward signature
    fwd_match = re.search(r'def forward\(self,?\s*(.*?)\):', content, re.DOTALL)
    if not fwd_match:
        return []

    def split_signature_args(sig: str) -> list[str]:
        args = []
        start = 0
        in_quote = False
        quote = ""
        for i, ch in enumerate(sig):
            if ch in {'"', "'"}:
                if in_quote and ch == quote:
                    in_quote = False
                    quote = ""
                elif not in_quote:
                    in_quote = True
                    quote = ch
            elif ch == "," and not in_quote:
                part = sig[start:i].strip()
                if part:
                    args.append(part)
                start = i + 1
        part = sig[start:].strip()
        if part:
            args.append(part)
        return args

    def parse_symbol_hint(annotation: str) -> int:
        match = re.search(r'Sym\((-?\d+)\)', annotation)
        return int(match.group(1)) if match else 32

    def parse_dim(dim: str) -> int:
        try:
            return int(dim)
        except ValueError:
            return 32

    sig = fwd_match.group(1)
    inputs = []
    for arg in split_signature_args(sig):
        match = re.match(r'\w+\s*:\s*"([^"]*)"', arg)
        if match is None:
            inputs.append({"kind": "scalar", "value": 1})
            continue

        annotation = match.group(1)
        if annotation.startswith("Sym("):
            inputs.append({"kind": "symint", "hint": parse_symbol_hint(annotation)})
            continue

        m = re.match(
            r'(\w+)\[([^\]]*)\](?:\[([^\]]*)\])?(.*)',
            annotation,
        )
        if m is None:
            inputs.append({"kind": "scalar", "value": 1})
            continue

        dtype_str, shape_str, stride_str, device_str = m.groups()
        dims = []
        for x in shape_str.split(','):
            x = x.strip()
            if not x:
                continue
            dims.append(parse_dim(x))
        stride = None
        if stride_str is not None:
            stride = []
            for x in stride_str.split(','):
                x = x.strip()
                if not x:
                    continue
                try:
                    stride.append(parse_dim(x))
                except ValueError:
                    stride = None
                    break
            if stride is not None:
                stride = tuple(stride)
        shape = tuple(dims)
        dtype = dtype_map.get(dtype_str, torch.float32)
        inputs.append({
            "shape": shape,
            "dtype": dtype,
            "stride": stride,
            "device": device_str.strip() or None,
        })

    return inputs


def _forward_takes_no_inputs(content: str) -> bool:
    from full_graph_harness import forward_takes_no_inputs
    return forward_takes_no_inputs(content)


def runnable_symbol_hints(graph_path: Path) -> dict[str, int]:
    """Hints of the backed symbols of a tlparse compile: its
    fx_graph_runnable (next to the post-grad graph) records each as a
    ``s10 = 1811`` line."""
    hints = {}
    for runnable in sorted(Path(graph_path).parent.glob("fx_graph_runnable*.txt")):
        for name, value in re.findall(r"^(s\d+) = (\d+)$", runnable.read_text(), flags=re.M):
            hints[name] = int(value)
    return hints


def _flatten_literal_input_specs(input_specs, source_code):
    import torch.utils._pytree as pytree
    from full_graph_harness import _root_graph_class

    tree = ast.parse(source_code)
    forward = next(node for node in _root_graph_class(tree).body
                   if isinstance(node, ast.FunctionDef) and node.name == "forward")
    specs_by_name = {arg.arg: spec for arg, spec in zip(forward.args.args[1:], input_specs)}
    bindings = {name: value for spec in input_specs
                for name, value in (spec.get("_symbol_bindings") or {}).items()}
    flat_specs = []
    args = []
    assignments = []
    used_names = set(specs_by_name)

    def rebuild(value, names):
        if isinstance(value, (tuple, list)):
            elements = [rebuild(item, names) for item in value]
            constructor = ast.Tuple if isinstance(value, tuple) else ast.List
            return constructor(elts=elements, ctx=ast.Load())
        if isinstance(value, dict):
            return ast.Dict(keys=[ast.parse(repr(key), mode="eval").body for key in value],
                            values=[rebuild(item, names) for item in value.values()])
        return ast.Name(id=next(names), ctx=ast.Load())

    for arg in forward.args.args:
        spec = specs_by_name.get(arg.arg)
        if spec is None:
            args.append(arg)
            continue
        value = spec.get("value")
        if spec.get("kind") != "scalar" or not isinstance(value, (tuple, list, dict)):
            args.append(arg)
            flat_specs.append({**spec, "name": arg.arg})
            continue
        leaves, _ = pytree.tree_flatten(value)
        names = []
        for index, leaf in enumerate(leaves):
            name = f"{arg.arg}_{index}"
            while name in used_names:
                name += "_"
            used_names.add(name)
            names.append(name)
            args.append(ast.arg(arg=name))
            flat_specs.append({"name": name, "kind": "scalar", "value": leaf})
        assignments.append(ast.Assign(targets=[ast.Name(id=arg.arg, ctx=ast.Store())],
                                      value=rebuild(value, iter(names))))
    forward.args.args = args
    forward.body = assignments + forward.body
    if flat_specs and bindings:
        flat_specs[0]["_symbol_bindings"] = bindings
    return flat_specs, ast.unparse(ast.fix_missing_locations(tree))


def _render_retained_graph_inputs(content, input_specs, observations=None):
    """Keep retained graph annotations aligned with the captured input specs."""
    import ast
    from full_graph_harness import _DTYPE_SHORT_NAMES, _normalize_dtype_name, _root_graph_class

    tree = ast.parse(content)
    for node in ast.walk(tree):
        annotation = getattr(node, "annotation", None)
        if observations is not None and isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation.value = re.sub(
                r"\b\w+\b", lambda match: str(observations.get(match[0], match[0])), annotation.value)
    forward = next(node for node in _root_graph_class(tree).body
                   if isinstance(node, ast.FunctionDef) and node.name == "forward")
    args = [arg for arg in forward.args.posonlyargs + forward.args.args if arg.arg != "self"]
    short_names = {dtype: short for short, dtype in _DTYPE_SHORT_NAMES.items()}
    for arg, spec in zip(args, input_specs):
        if spec.get("kind") == "scalar":
            arg.annotation = None
        elif spec.get("kind") in {"symint", "symfloat"} and spec.get("symbolic_expr"):
            arg.annotation = ast.Constant(value=f"Sym({spec['symbolic_expr']})")
        elif spec.get("kind") == "tensor":
            dtype = _normalize_dtype_name(spec["dtype"])
            dims = list(spec["shape"])
            strides = list(spec["stride"]) if spec.get("stride") is not None else None
            for key, values, expression_key in (
                ("symbolic_dims", dims, "symbol"), ("symbolic_stride_dims", strides, "expr"),
            ):
                for entry in spec.get(key, []):
                    values[int(entry["dim"])] = entry[expression_key]
            shape = ", ".join(map(str, dims))
            annotation = f"{short_names[dtype]}[{shape}]"
            if strides is not None:
                annotation += "[" + ", ".join(map(str, strides)) + "]"
            annotation += str(spec.get("device") or "")
            arg.annotation = ast.Constant(value=annotation)
    return ast.unparse(tree)


def load_graph_module(
    graph_path: Path,
    symbol_hints: dict[str, int] | None = None,
    *,
    tracing_mode: str | None = None,
    annotation_path: Path | None = None,
):
    """Load a post-grad graph txt or fx_graph_runnable as an FX GraphModule.

    Handles two formats:
    - inductor_post_grad_graph_*.txt: has `class <lambda>(torch.nn.Module):`
    - fx_graph_runnable_*.txt: has `from torch.nn import *`, class Repro,
      __init__ with submodule constructors, and `if __name__` block.

    Strategy:
    1. Read concrete InputWriter inputs and optional paired annotations
    2. Validate the graph class whose signature describes those inputs
    3. Restore referenced tensor attributes
    4. Trace the instantiated module with make_fx to produce a GraphModule

    ``tracing_mode="fake"`` traces without running the graph: inputs and the
    tensor attributes recreated from the printed graph are FakeTensors on the
    graph's devices (no GPU needed), so no device memory is allocated and
    value-dependent ops (repeat_interleave with output_size) cannot assert.
    Side-effect ops registered in mask_rules are stripped from the source
    when nothing reads their results.
    """
    import re
    import torch
    import torch.nn
    import torch.fx as fx
    import torch._inductor.inductor_prims  # noqa: F401 - registers prims.fma, inductor seeds

    content = graph_path.read_text()

    # Fix 1: Replace `class <lambda>` with `class Repro` (invalid Python syntax)
    content = content.replace("class <lambda>", "class Repro")

    # Fix 2: Strip `if __name__ == '__main__':` blocks to avoid running the graph.
    # These blocks compile/run the model which we don't want.
    content = re.sub(
        r'^if __name__\s*==\s*[\'"]__main__[\'"]:\s*\n(?:(?:[ \t]+.*)?\n)*',
        '', content, flags=re.MULTILINE
    )

    # Also strip `mod = Repro()` lines at module level that appear before __main__
    # (the file creates the instance itself which we'll do ourselves)
    content = re.sub(r'^mod\s*=\s*Repro\(\)\s*$', '', content, flags=re.MULTILINE)

    from mask_rules import strip_side_effect_source

    content, stripped, strip_blocked = strip_side_effect_source(content)

    try:
        from full_graph_harness import (
            _validate_tensor_layout,
            load_graph_class_from_source,
            load_full_graph_definition,
            load_full_graph_sidecar,
            instantiate_full_graph,
            parse_full_graph_inputs,
        )

        # Extract concrete values from the runnable and symbolic relationships from
        # the paired post-grad graph. The runnable alone has no shape annotations.
        saved_sidecar = load_full_graph_sidecar(graph_path) if annotation_path is None else {}
        saved_definition = (
            load_full_graph_definition(graph_path, symbol_bindings=symbol_hints,
                                       allow_unbound=tracing_mode in {None, "symbolic"})
            if saved_sidecar.get("inputs") is not None else None
        )
        if saved_definition is not None:
            from input_codec import evaluate_spec

            template_bindings = dict(saved_definition.metadata.get("symbol_bindings") or {})
            for name, definition in (saved_sidecar.get("symbols") or {}).items():
                template_bindings.setdefault(name, definition.get("optimization_hint", 2))
            reader_specs = [dict(evaluate_spec(spec, template_bindings, saved_sidecar.get("symbols")))
                            for spec in saved_definition.input_specs]
            for spec, saved_spec in zip(reader_specs, saved_sidecar["inputs"]):
                symbolic = saved_spec.get("symbolic") or {}
                for key, source_key, expression_key in (
                    ("symbolic_dims", "shape_exprs", "symbol"),
                    ("symbolic_stride_dims", "stride_exprs", "expr"),
                ):
                    expressions = symbolic.get(source_key) or []
                    if expressions:
                        spec[key] = [{"dim": dim, expression_key: expr}
                                     for dim, expr in enumerate(expressions) if expr is not None]
                if symbolic.get("offset_expr") is not None:
                    spec["symbolic_storage_offset"] = symbolic["offset_expr"]
                if saved_spec.get("storage_nbytes_expr") is not None:
                    spec["storage_nbytes_expr"] = saved_spec["storage_nbytes_expr"]
            if reader_specs:
                reader_specs[0]["_symbol_bindings"] = (
                    saved_definition.metadata.get("symbol_bindings") or {}
                )
        else:
            reader_specs = _parse_input_shapes_from_reader(content)
        annotation_content = (
            annotation_path.read_text().replace("class <lambda>", "class Repro")
            if annotation_path is not None else content
        )
        if annotation_path is not None:
            annotation_content, annotation_stripped, annotation_blocked = (
                strip_side_effect_source(annotation_content)
            )
            if sorted(annotation_stripped) != sorted(stripped):
                raise ValueError(
                    "runnable and post-grad graph disagree on strippable "
                    f"side-effect ops: {stripped} vs {annotation_stripped}"
                )
            strip_blocked = strip_blocked + annotation_blocked
        side_effects = {
            "stripped": stripped,
            "blocked": [list(item) for item in strip_blocked],
        }
        annotation_specs = (
            parse_full_graph_inputs(annotation_content)
            if saved_definition is not None or annotation_path is not None or not reader_specs
            else []
        )
        graph_content = annotation_content
        selected_path = annotation_path if annotation_path is not None else graph_path
        input_shapes = _merge_input_specs(reader_specs, annotation_specs)
        for spec in input_shapes:
            if spec.get("kind") == "symint":
                expr = spec.get("symbolic_expr")
                if expr is None or not any(isinstance(node, ast.Name)
                                           for node in ast.walk(ast.parse(expr, mode="eval"))):
                    spec["kind"] = "scalar"
                    spec.pop("symbolic_expr", None)
        if saved_definition is not None and tracing_mode is None:
            dynamic = saved_sidecar.get("symbols") or any(spec.get(key) for spec in input_shapes for key in (
                "symbolic_expr", "symbolic_dims", "symbolic_stride_dims", "symbolic_storage_offset",
                "storage_nbytes_expr",
            ))
            tracing_mode = "symbolic" if dynamic else "real"
        if annotation_path is not None and _forward_takes_no_inputs(graph_content):
            input_shapes = []
        elif not input_shapes:
            input_shapes = _parse_input_shapes_from_annotations(graph_content)

        graph_cls = (
            saved_definition.graph_cls if saved_definition is not None
            else load_graph_class_from_source(graph_content, selected_path)
        )

        # Instantiate -- this runs __init__ which may register buffers/submodules
        instance = (
            instantiate_full_graph(saved_definition, default_device="cuda" if torch.cuda.is_available() else "cpu")
            if saved_definition is not None else graph_cls()
        )

        # Recreate saved self.* tensor attributes referenced by printed full graphs.
        # Their values do not affect partitioning; shape/dtype/device do.
        from full_graph_harness import (
            _resolve_device,
            _torch_dtype,
            make_inputs_from_full_graph_specs,
            parse_full_graph_tensor_attrs,
        )

        static_fake_mode = None
        if tracing_mode == "fake":
            from torch._subclasses.fake_tensor import FakeTensorMode
            from torch.fx.experimental.symbolic_shapes import ShapeEnv

            static_fake_mode = FakeTensorMode(
                allow_non_fake_inputs=True,
                shape_env=ShapeEnv(),
                static_shapes=True,
            )
        dev = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        if static_fake_mode is not None:
            # Fake tensors need no GPU: keep the graph's own device. Unannotated inputs take the graph's single
            # annotated device type, else cuda:0.
            annotated = {
                ("cuda" if str(s.get("device")).startswith("cuda") else "cpu")
                for s in [*(x for x in input_shapes if isinstance(x, dict)),
                          *parse_full_graph_tensor_attrs(graph_content).values()]
                if s.get("device")
            }
            dev = torch.device("cpu") if annotated == {"cpu"} else torch.device("cuda:0")
        if saved_definition is None and not hasattr(instance, 'graph') and static_fake_mode is None:
            instance = instance.to(dev)
        fake_attr_records = {}
        recorded_attrs = saved_sidecar.get("tensor_attrs") or {}
        existing_attrs = dict(instance.named_buffers()) | dict(instance.named_parameters())
        missing_attrs = {name: spec for name, spec in
                         {**parse_full_graph_tensor_attrs(graph_content), **recorded_attrs}.items()
                         if name not in existing_attrs and not hasattr(instance, name)}
        source_attrs = {}
        if annotation_path is not None and missing_attrs:
            source_instance = load_graph_class_from_source(content, graph_path)()
            source_attrs = {name: value for name, value in
                            (*source_instance.named_buffers(), *source_instance.named_parameters())
                            if name in missing_attrs}
            del source_instance
        for attr_name, spec in missing_attrs.items():
            if attr_name not in recorded_attrs:
                spec = {**spec, "generator": {"kind": "constant", "value": 0}}
                spec.pop("gen", None)
            source_value = source_attrs.get(attr_name)
            if source_value is not None:
                _validate_tensor_layout(tuple(spec["shape"]), spec.get("stride"), 0)
                if tuple(spec["shape"]) != tuple(source_value.shape) or _torch_dtype(spec["dtype"]) != source_value.dtype:
                    raise ValueError(f"paired tensor attribute {attr_name!r} disagrees with runnable shape/dtype")
            if static_fake_mode is not None:
                # Shape/dtype/stride/device are all tracing needs; the sidecar gets what the real path would record.
                attr_dev = (torch.device("cuda:0") if str(spec.get("device") or dev).startswith("cuda")
                            else torch.device("cpu"))
                stride = spec.get("stride")
                with static_fake_mode:
                    if stride is not None:
                        buf = torch.empty_strided(tuple(spec["shape"]), tuple(stride),
                                                  dtype=_torch_dtype(spec["dtype"]), device=attr_dev)
                    else:
                        buf = torch.empty(tuple(spec["shape"]), dtype=_torch_dtype(spec["dtype"]), device=attr_dev)
                fake_attr_records[attr_name] = source_value if source_value is not None else spec
            elif source_value is not None:
                buf = source_value.to(_resolve_device(spec.get("device"), str(dev)))
                if spec.get("stride") is not None and tuple(spec["stride"]) != buf.stride():
                    buf, = make_inputs_from_full_graph_specs([spec], default_device=str(dev))
                    with torch.no_grad():
                        buf.copy_(source_value)
            else:
                buf, = make_inputs_from_full_graph_specs([spec], default_device=str(dev))
            parent, _, leaf = attr_name.rpartition(".")
            owner = instance.get_submodule(parent) if parent else instance
            owner.register_buffer(leaf, buf)

        # If already a GraphModule (has .graph), return directly
        if hasattr(instance, 'graph'):
            instance.meta["better_benchmark_side_effects"] = side_effects
            return instance

        # Otherwise, trace with make_fx to produce a proper GraphModule
        if not input_shapes and not _forward_takes_no_inputs(graph_content):
            print(f"  No input shapes found for {graph_path.name}")
            return None

        from torch.fx.experimental.proxy_tensor import make_fx


        def normalize_input_spec(spec):
            if isinstance(spec, dict):
                return spec
            shape, dtype = spec
            return {"shape": shape, "dtype": dtype, "stride": None, "device": None}

        def make_tensor_from_spec(spec):
            if spec.get("kind") == "symfloat":
                return float(spec["value"])
            if spec.get("kind") == "symint":
                value = spec.get("value", spec.get("hint"))
                if value is None:
                    raise ValueError(
                        f"reader has no concrete value for SymInt {spec.get('name')!r}"
                    )
                return int(value)
            if spec.get("kind") == "scalar":
                return spec.get("value", 1)
            if spec.get("kind") == "generator":
                if tracing_mode in {"symbolic", "fake"}:
                    return None
                device_type = spec.get("device_type", "cpu")
                device_index = int(spec.get("device_index", 0))
                if device_type == "cuda" and not torch.cuda.is_available():
                    device_type = "cpu"
                    device_index = 0
                return torch.Generator(device=torch.device(device_type, device_index))
            if spec.get("kind") == "unsupported":
                raise ValueError(
                    f"reader cannot reconstruct {spec.get('reader_kind')} input "
                    f"{spec.get('name')!r}"
                )

            shape = tuple(spec["shape"])
            dtype = spec["dtype"]
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype.removeprefix("torch."))
            stride = spec.get("stride")
            storage_offset = int(spec.get("storage_offset", 0) or 0)
            device_text = spec.get("device") or ""
            if device_text.startswith("cuda") and (
                static_fake_mode is not None or torch.cuda.is_available()
            ):
                tensor_dev = torch.device("cuda:0")
            elif device_text.startswith("cpu"):
                tensor_dev = torch.device("cpu")
            else:
                tensor_dev = dev

            if not dtype.is_floating_point and not dtype.is_complex:
                make_base = lambda size: torch.zeros(size, dtype=dtype, device=tensor_dev)
            elif str(dtype).startswith("torch.float8"):
                make_base = lambda size: torch.randn(
                    size, dtype=torch.float32, device=tensor_dev
                ).to(dtype)
            else:
                make_base = lambda size: torch.randn(size, dtype=dtype, device=tensor_dev)
            if static_fake_mode is not None:
                make_real = make_base

                def make_base(size):
                    with static_fake_mode:
                        return make_real(size)

            if stride is not None or storage_offset or spec.get("storage_nbytes") is not None:
                if stride is None:
                    stride = []
                    running = 1
                    for dim in reversed(shape):
                        stride.append(running)
                        running *= max(int(dim), 1)
                    stride.reverse()
                if len(stride) != len(shape):
                    raise ValueError("input stride rank does not match shape rank")
                storage_size = storage_offset + sum(
                    s * (d - 1) for s, d in zip(stride, shape) if d > 1
                ) + 1
                if spec.get("storage_nbytes") is not None:
                    storage_size = max(storage_size, (int(spec["storage_nbytes"]) + dtype.itemsize - 1) // dtype.itemsize)
                return make_base((storage_size,)).as_strided(
                    shape,
                    stride,
                    storage_offset=storage_offset,
                )
            return make_base(shape)

        if tracing_mode is None and annotation_path is None:
            # FAITHFUL DYNAMIC RECAPTURE (idempotence): a saved full graph whose
            # forward annotations carry symbolic dims/symints (e.g. arg4_1:
            # "f32[64,64,s16,s82][64*s16*s82,...]" + arg2_1:"Sym(s16)") must be
            # re-traced SYMBOLICALLY, with the symint inputs sharing the SAME
            # symbols as the tensor dynamic dims — else make_fx(real) bakes them to
            # their hints and a dynamic graph recaptures as a STATIC region
            # (frozen dims + lifted _shape_param const list). The lossy local
            # annotation parser collapses s16->hint and strides->garbage, so use
            # full_graph_harness.parse_full_graph_inputs (keeps symbol names +
            # exprs) and reconstruct shared ShapeEnv symbols. Static graphs (no
            # symbolic spec) keep the original real-mode path untouched.
            try:
                gm = symbolic_retrace(instance, content, graph_path, dev,
                                      symbol_hints=symbol_hints)
            except ValueError as e:
                # A dynamic graph whose symbolic rebuild failed must NOT
                # recapture as static: that silently corrupts point/family
                # identity and breaks f(f(x)) == f(x). A skipped graph is
                # visible and recoverable, a wrong recapture is neither.
                print(f"  ERROR: {e} — refusing to recapture a dynamic graph as static")
                return None
            if gm is not None:
                return gm
            tracing_mode = "real"
        tracing_mode = tracing_mode or "real"
        normalized_specs = [normalize_input_spec(spec) for spec in input_shapes]
        for spec in normalized_specs:
            if spec.get("kind", "tensor") != "tensor":
                continue
            _validate_tensor_layout(
                tuple(spec["shape"]),
                spec.get("stride"),
                int(spec.get("storage_offset", 0) or 0),
            )
        from full_graph_harness import make_inputs_from_full_graph_specs

        alias_indices = [index for index, spec in enumerate(normalized_specs)
                         if spec.get("alias_group") is not None]
        alias_specs = []
        for index in alias_indices:
            spec = dict(normalized_specs[index])
            spec["dtype"] = str(spec["dtype"]).removeprefix("torch.")
            spec["device"] = spec.get("device") or str(dev)
            if not spec.get("gen") and not spec.get("generator"):
                dtype = getattr(torch, spec["dtype"])
                if not dtype.is_floating_point and not dtype.is_complex:
                    spec["gen"] = {"kind": "constant", "value": 0}
            alias_specs.append(spec)
        symbolic_fake_mode = None

        # A post-grad graph can view a tensor that only Inductor's IR can
        # view, e.g. a padded matmul's sliced output; eager rejects it. Such
        # a view is traced as a reshape (a copy), only when the view would
        # raise. The graph is rejected if anything could observe the lost
        # aliasing (see _check_copied_views).
        copied_views = []

        def view_or_reshape(a, size):
            from torch._prims_common import infer_size
            from torch._subclasses.fake_impls import (
                _compute_stride,
                _view_has_unbacked_input,
            )

            if _view_has_unbacked_input(a, size):
                return NotImplemented
            try:
                shape = infer_size(size, a.numel())
            except (RuntimeError, ValueError):
                return NotImplemented
            if _compute_stride(a.shape, a.stride(), shape) is not None:
                return NotImplemented
            copied_views.append((tuple(a.shape), tuple(a.stride()), tuple(size)))
            return torch.ops.aten.reshape.default(a, size)

        decompositions = {
            torch.ops.aten.view.default: view_or_reshape,
            # What make_fx installs when it is given no table.
            torch.ops.aten.detach.default: (
                torch._decomp.decompositions.nop_decomposition
            ),
        }
        if tracing_mode == "symbolic":
            from torch.fx.experimental.symbolic_shapes import ShapeEnv
            from torch._subclasses.fake_tensor import FakeTensorMode
            symbolic_fake_mode = FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True)
        with symbolic_fake_mode if symbolic_fake_mode is not None else nullcontext():
            alias_inputs = dict(zip(alias_indices, make_inputs_from_full_graph_specs(
                alias_specs, default_device=str(dev))))
            inputs = [alias_inputs[index] if index in alias_inputs else make_tensor_from_spec(spec)
                      for index, spec in enumerate(normalized_specs)]

        for spec, value in zip(input_shapes, inputs):
            if torch.is_tensor(value):
                spec.setdefault("storage_nbytes", value.untyped_storage().nbytes())
        from full_graph_harness import _source_symbol_observations

        source_observations = _source_symbol_observations(input_shapes)
        if saved_definition is not None and saved_sidecar.get("symbols"):
            bindings = saved_definition.metadata.get("symbol_bindings") or {}
            source_observations = {name: value for name, value in source_observations.items()
                                   if name not in saved_sidecar["symbols"] or name in bindings}
        if tracing_mode == "symbolic":
            captured_dynamic = any(spec.get(key) for spec in input_shapes for key in (
                "symbolic_expr", "symbolic_dims", "symbolic_stride_dims", "symbolic_storage_offset",
                "storage_nbytes_expr",
            ))
            if captured_dynamic:
                from saved_graph_replay import _build_symbolic_inputs

                symbolic_specs = []
                offsets = {}
                capacities = {}
                for index, (source, concrete) in enumerate(zip(input_shapes, inputs)):
                    spec = dict(source)
                    if spec.get("kind") in {"symint", "symfloat"}:
                        spec["expr"] = spec.get("symbolic_expr")
                    elif spec.get("kind") in {"generator", "scalar"}:
                        spec.update(kind="scalar", value=concrete)
                    else:
                        spec["device"] = str(concrete.device)
                        for key, slots, expression_key in (
                            ("shape", "symbolic_dims", "symbol"),
                            ("stride", "symbolic_stride_dims", "expr"),
                        ):
                            if spec.get(slots):
                                values = list(spec[key])
                                for entry in spec[slots]:
                                    values[int(entry["dim"])] = entry[expression_key]
                                spec[key] = values
                        if spec.get("symbolic_storage_offset"):
                            offsets[index] = {"kind": "symint", "expr": spec["symbolic_storage_offset"]}
                        if spec.get("alias_group") is not None and spec.get("storage_nbytes_expr") is not None:
                            group = spec["alias_group"]
                            capacity = {"kind": "symint", "expr": spec["storage_nbytes_expr"]}
                            if capacities.setdefault(group, capacity) != capacity:
                                raise ValueError("alias group members disagree on symbolic capacity")
                    symbolic_specs.append(spec)
                rebuilt = _build_symbolic_inputs(symbolic_specs + list(offsets.values()) + list(capacities.values()),
                                                 torch.device("cpu"),
                                                 symbol_hints=source_observations,
                                                 symbol_definitions=saved_sidecar.get("symbols"),
                                                 fake_mode=symbolic_fake_mode)
                if rebuilt is None:
                    raise ValueError("cannot rebuild symbolic input layouts")
                fake_mode, symbolic_inputs = rebuilt
                fake_mode.allow_non_fake_inputs = True
                extra_inputs = symbolic_inputs[len(input_shapes):]
                offset_values = dict(zip(offsets, extra_inputs[:len(offsets)]))
                capacity_values = dict(zip(capacities, extra_inputs[len(offsets):]))
                symbolic_inputs = symbolic_inputs[:len(input_shapes)]
                with fake_mode:
                    symbolic_storages = {}
                    alias_bases = {index: fake_mode.from_tensor(inputs[index], static_shapes=True)
                                   for index in alias_indices}
                    for index, (spec, value) in enumerate(zip(input_shapes, symbolic_inputs)):
                        if spec.get("kind") != "tensor":
                            continue
                        base = alias_bases.get(index)
                        group = spec.get("alias_group")
                        if group in capacity_values:
                            if group not in symbolic_storages:
                                symbolic_storages[group] = torch.empty(
                                    [capacity_values[group]], dtype=torch.uint8, device=value.device)
                            base = symbolic_storages[group].view(value.dtype)
                        offset = offset_values.get(index, int(spec.get("storage_offset", 0) or 0))
                        if base is not None:
                            symbolic_inputs[index] = base.as_strided(value.shape, value.stride(), offset)
                        elif index in offset_values or offset:
                            extent = offset + sum(st * (dim - 1) for st, dim in zip(value.stride(), value.shape)) + 1
                            extent = torch.sym_max(extent, offset)
                            base = torch.empty((extent,), dtype=value.dtype, device=value.device)
                            symbolic_inputs[index] = base.as_strided(value.shape, value.stride(), offset)
                    gm = make_fx(instance, decomposition_table=decompositions, tracing_mode="symbolic",
                                 _allow_non_fake_inputs=True)(*symbolic_inputs)
            else:
                gm = make_fx(instance, decomposition_table=decompositions, tracing_mode="fake",
                             _allow_non_fake_inputs=True)(*inputs)
        else:
            captured_dynamic = False
            gm = make_fx(instance, decomposition_table=decompositions, tracing_mode=tracing_mode,
                         _allow_non_fake_inputs=True)(*inputs)
            input_shapes = [
                {key: value for key, value in spec.items()
                 if not key.startswith("symbolic_") and key != "storage_nbytes_expr"}
                for spec in input_shapes
            ]
            for spec in input_shapes:
                if spec.get("kind") in {"symint", "symfloat"}:
                    spec["kind"] = "scalar"
        if copied_views:
            _check_copied_views(gm, copied_views)
        structured_constants = any(spec.get("kind") == "scalar"
                                   and isinstance(spec.get("value"), (tuple, list, dict))
                                   for spec in input_shapes)
        retain_source = annotation_path is not None or captured_dynamic or structured_constants or any(
            spec.get("kind") == "generator" for spec in normalized_specs)
        source_code = annotation_content.replace("class <lambda>", "class Repro") if retain_source else None
        if retain_source:
            source_tree = ast.parse(source_code)
            source_classes = [node for node in source_tree.body if isinstance(node, ast.ClassDef)
                              and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in node.bases)]
            source_code = "\n\n".join(ast.get_source_segment(source_code, node) for node in source_classes)
        if structured_constants:
            input_shapes, source_code = _flatten_literal_input_specs(input_shapes, source_code)
        gm.meta["better_benchmark_input_specs"] = input_shapes
        gm.meta["better_benchmark_source_symbol_observations"] = source_observations
        gm.meta["better_benchmark_reader_inputs_observed"] = bool(reader_specs) and (
            saved_definition is None or set(saved_sidecar.get("symbols") or {})
            <= set(saved_definition.metadata.get("symbol_bindings") or {}))
        gm.meta["better_benchmark_captured_dynamic"] = captured_dynamic
        gm.meta["better_benchmark_side_effects"] = side_effects
        if captured_dynamic and saved_sidecar.get("symbols"):
            gm.meta["better_benchmark_saved_symbol_contract"] = {
                "symbols": saved_sidecar["symbols"], "guards": saved_sidecar.get("guards", []),
            }
        if retain_source:
            if not captured_dynamic or annotation_path is None:
                source_code = _render_retained_graph_inputs(
                    source_code, input_shapes, None if captured_dynamic else source_observations)
            gm.meta["better_benchmark_source_code"] = source_code
            gm.meta["better_benchmark_source_tensor_attrs"] = {
                **dict(instance.named_buffers()), **dict(instance.named_parameters()), **fake_attr_records,
            }
        return gm

    except Exception as e:
        print(f"  Failed to load {graph_path.name}: {e}")
        return None


def _check_copied_views(gm, copied_views) -> None:
    """Reject a graph in which a view traced as a copy could change results.

    A copy loses the view's aliasing, which matters if anything writes to
    memory (an in-place op or a mutating higher-order op anywhere in the
    graph) or reads the copy's storage directly (as_strided on the copy or
    on a view of it).
    """
    import torch

    aten = torch.ops.aten
    functional_hops = {
        "auto_functionalized",
        "auto_functionalized_v2",
        "triton_kernel_wrapper_functional",
    }
    storage_ops = {
        aten.as_strided.default,
        aten.as_strided_.default,
        aten.as_strided_scatter.default,
    }
    copies = {
        node
        for node in gm.graph.nodes
        if node.target is aten._unsafe_view.default
        and getattr(node.args[0], "target", None) is aten.clone.default
    }
    aliases = set(copies)
    for node in gm.graph.nodes:
        target = node.target
        if isinstance(target, torch._ops.HigherOrderOperator):
            if target.name() not in functional_hops:
                raise ValueError(
                    f"graph views a tensor eager cannot view {copied_views[0]} "
                    f"and calls {target.name()}"
                )
            continue
        if not isinstance(target, torch._ops.OpOverload):
            continue
        if target._schema.is_mutable:
            raise ValueError(
                f"graph views a tensor eager cannot view {copied_views[0]} "
                "and has in-place ops"
            )
        reads_copy = any(arg in aliases for arg in node.all_input_nodes)
        if reads_copy and target in storage_ops:
            raise ValueError(
                f"graph views a tensor eager cannot view {copied_views[0]} "
                "and reads its storage with as_strided"
            )
        returns = target._schema.returns
        if reads_copy and returns and returns[0].alias_info is not None:
            aliases.add(node)


def process_graph_with_hook(gm, label: str, output_dir: Path, suite: str):
    """Run the capture hook's partitioning on a loaded GraphModule."""
    import torch
    from capture_hook import _CaptureState
    from merge_captures import merge_one_capture

    cap_dir = Path(tempfile.mkdtemp())
    state = _CaptureState(str(cap_dir), label=label)

    try:
        state.process_graph(gm)
        state.finalize()

        index_path = cap_dir / "index.json"
        if not index_path.exists():
            return 0

        n = merge_one_capture(cap_dir, output_dir, label, suite=suite, mode="infer")
        return n
    except Exception as e:
        print(f"  Process failed for {label}: {e}")
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=int, default=None,
                        help="GitHub Actions run ID to download from")
    parser.add_argument("--tlparse-dir", type=Path, default=None,
                        help="Already-downloaded tlparse directory")
    parser.add_argument("--suite", type=str, default="torchbench",
                        choices=["torchbench", "huggingface", "timm", "all"])
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/tmp/scratch_space/better_benchmark/repros"))
    parser.add_argument("--list-only", action="store_true",
                        help="Just list available graphs, don't process")
    parser.add_argument("--use-runnables", action="store_true",
                        help="Use fx_graph_runnable files directly instead of post_grad_graph")
    args = parser.parse_args()

    if args.tlparse_dir:
        tlparse_dir = args.tlparse_dir
    elif args.run_id:
        tlparse_dir = Path(tempfile.mkdtemp()) / "tlparse"
        suite_filter = args.suite if args.suite != "all" else None
        download_tlparse(args.run_id, suite_filter, tlparse_dir)
    else:
        parser.error("Must provide --run-id or --tlparse-dir")

    if args.use_runnables:
        graphs = find_fx_graph_runnables(tlparse_dir)
        print(f"Found {len(graphs)} fx_graph_runnable files")
    else:
        graphs = find_post_grad_graphs(tlparse_dir)
        print(f"Found {len(graphs)} inductor_post_grad_graph files")

    if args.list_only:
        for g in graphs:
            print(f"  {g.relative_to(tlparse_dir)}")
        return

    import torch
    runnable_graphs = graphs if args.use_runnables else find_fx_graph_runnables(tlparse_dir)
    paired_annotations = {runnable: annotation for runnable in runnable_graphs
                          if (annotation := find_matching_post_grad_graph(runnable)) is not None}
    paired_runnables = {annotation: runnable for runnable, annotation in paired_annotations.items()}
    total_regions = 0
    for i, graph_path in enumerate(graphs):
        label = infer_model_name(graph_path) + f"_graph{i}"
        print(f"[{i+1}/{len(graphs)}] {graph_path.name} ({label})...", end=" ", flush=True)

        runnable = graph_path if args.use_runnables else paired_runnables.get(graph_path)
        annotation = paired_annotations.get(runnable)
        source_path = runnable or graph_path
        gm = load_graph_module(source_path, symbol_hints=runnable_symbol_hints(source_path),
                               annotation_path=annotation,
                               tracing_mode="symbolic" if annotation is not None else None)
        if gm is None:
            print("SKIP (load failed)")
            continue

        import copy
        n = process_graph_with_hook(copy.deepcopy(gm), label, args.output_dir, args.suite)
        total_regions += n
        print(f"{n} regions")

    print(f"\nDone: {total_regions} regions from {len(graphs)} graphs")


if __name__ == "__main__":
    main()
