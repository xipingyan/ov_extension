#!/usr/bin/env python3
"""Generate an OpenVINO IR (xml + bin) that contains the demo extension op ExtScaleAdd (ve1).

Graph: Parameter(x) -> ExtScaleAdd(alpha, beta) -> Relu -> Result
Semantics of ExtScaleAdd: y = x * alpha + beta (element-wise). The op has no weights, so the .bin is empty.
Only the Python standard library is used (no openvino python package needed).

Usage: 2_make_demo_model.py [--out-dir DIR] [--name NAME] [--shape 1,3,224,224]
                            [--alpha 2.5] [--beta -1.0] [--precision f32|f16]
"""
import argparse
import os

PRECISION = {"f32": "FP32", "f16": "FP16"}


def dims(shape):
    return "".join(f"\n\t\t\t\t\t<dim>{d}</dim>" for d in shape)


def build_xml(name, shape, alpha, beta, prec):
    p = PRECISION[prec]
    d = dims(shape)
    shape_str = ",".join(str(s) for s in shape)
    return f"""<?xml version="1.0"?>
<net name="{name}" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="{shape_str}" element_type="{prec}" />
			<output>
				<port id="0" precision="{p}" names="x">{d}
				</port>
			</output>
		</layer>
		<layer id="1" name="scale_add" type="ExtScaleAdd" version="ve1">
			<data alpha="{alpha}" beta="{beta}" />
			<input>
				<port id="0" precision="{p}">{d}
				</port>
			</input>
			<output>
				<port id="1" precision="{p}" names="scale_add">{d}
				</port>
			</output>
		</layer>
		<layer id="2" name="relu" type="ReLU" version="opset1">
			<input>
				<port id="0" precision="{p}">{d}
				</port>
			</input>
			<output>
				<port id="1" precision="{p}" names="y">{d}
				</port>
			</output>
		</layer>
		<layer id="3" name="y/Result" type="Result" version="opset1">
			<input>
				<port id="0" precision="{p}">{d}
				</port>
			</input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
		<edge from-layer="1" from-port="1" to-layer="2" to-port="0" />
		<edge from-layer="2" from-port="1" to-layer="3" to-port="0" />
	</edges>
	<rt_info />
</net>
"""


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(root, "models"))
    ap.add_argument("--name", default="ext_scale_add")
    ap.add_argument("--shape", default="1,3,224,224")
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--beta", type=float, default=-1.0)
    ap.add_argument("--precision", choices=list(PRECISION), default="f32")
    args = ap.parse_args()

    shape = [int(s) for s in args.shape.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    xml_path = os.path.join(args.out_dir, args.name + ".xml")
    bin_path = os.path.join(args.out_dir, args.name + ".bin")
    with open(xml_path, "w") as f:
        f.write(build_xml(args.name, shape, args.alpha, args.beta, args.precision))
    open(bin_path, "wb").close()  # no constants -> empty weights file
    print(f"[model] wrote {xml_path}")
    print(f"[model] wrote {bin_path}")


if __name__ == "__main__":
    main()
