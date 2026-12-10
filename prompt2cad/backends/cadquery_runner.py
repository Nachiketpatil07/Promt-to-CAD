"""Subprocess entry point: execute a CadQuery script, measure the result.

usage: python -m prompt2cad.backends.cadquery_runner <script.py> [out_dir]

Prints one line `P2C_RESULT:{json}` with the measurements or the error.
Runs in its own process so a bad LLM script cannot hang or crash the caller.
"""
import json
import math
import sys
import traceback
from pathlib import Path

MARK = "P2C_RESULT:"


def measure(result):
    import cadquery as cq

    if isinstance(result, cq.Workplane):
        objs = [o for o in result.vals() if isinstance(o, cq.Shape)]
        if not objs:
            raise ValueError("`result` Workplane holds no solid")
        shape = objs[0] if len(objs) == 1 else cq.Compound.makeCompound(objs)
    elif isinstance(result, cq.Shape):
        shape = result
    else:
        raise TypeError(f"`result` must be a cadquery Workplane or Shape, got {type(result).__name__}")

    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)  # exact, not tolerance-padded
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    com = cq.Shape.centerOfMass(shape)
    vol = shape.Volume()
    if not math.isfinite(vol) or vol <= 0:
        raise ValueError(f"model volume is {vol}; the solid is empty or invalid")
    return shape, {
        "volume": vol,
        "bbox": [xmin, xmax, ymin, ymax, zmin, zmax],
        "com": [com.x, com.y, com.z],
        "solids": len(shape.Solids()),
        "faces": len(shape.Faces()),
        "valid": shape.isValid(),
    }


def main():
    script = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    code = script.read_text(encoding="utf-8")
    try:
        ns: dict = {"__name__": "__p2c__"}
        exec(compile(code, "generated_model.py", "exec"), ns)
        if "result" not in ns:
            raise NameError("the script must assign the final solid to a variable named `result`")
        shape, meas = measure(ns["result"])
        if out_dir:
            import cadquery as cq

            out_dir.mkdir(parents=True, exist_ok=True)
            cq.exporters.export(shape, str(out_dir / "model.step"))
            cq.exporters.export(shape, str(out_dir / "model.stl"), tolerance=0.05, angularTolerance=0.2)
        print(MARK + json.dumps({"ok": True, "measurements": meas}))
    except BaseException as e:  # noqa: BLE001 - report everything back
        tb = traceback.format_exc(limit=4)
        # keep only frames from the generated script: that's what the LLM can fix
        print(MARK + json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": tb[-1500:]}))


if __name__ == "__main__":
    main()
