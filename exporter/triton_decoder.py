"""Build the Triton "decoder" for translation: the exported decoder plus an ArgMax over the
last position, so Triton returns the next token id ("next_token", int64 [batch, 1]) instead
of vocabulary-sized logits. Greedy decoding is unchanged: ArgMax keeps the first maximum,
like the in-process decoder. The weights are not copied: the new graph keeps pointing to the
same external data files, which the caller hardlinks next to it.

Usage: triton_decoder.py <folder with decoder_model.onnx> <output model.onnx>
"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main(source, target):
    model = onnx.load(str(Path(source) / "decoder_model.onnx"), load_external_data=False)
    graph = model.graph
    if not any(output.name == "logits" for output in graph.output):
        sys.exit("decoder_model.onnx has no 'logits' output")
    graph.initializer.extend([
        helper.make_tensor("next_token_starts", TensorProto.INT64, [1], [-1]),
        helper.make_tensor("next_token_ends", TensorProto.INT64, [1], [2**63 - 1]),
        helper.make_tensor("next_token_axes", TensorProto.INT64, [1], [1]),
    ])
    graph.node.extend([
        helper.make_node("Slice", ["logits", "next_token_starts", "next_token_ends", "next_token_axes"],
                         ["last_logits"], name="next_token_slice"),
        helper.make_node("ArgMax", ["last_logits"], ["next_token"], axis=2, keepdims=0,
                         select_last_index=0, name="next_token_argmax"),
    ])
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("next_token", TensorProto.INT64, ["batch_size", 1]))
    onnx.save(model, target)
    # External data files the graph reads, so the caller can link them next to the model.
    locations = sorted({entry.value for tensor in graph.initializer
                        for entry in tensor.external_data if entry.key == "location"})
    print("\n".join(locations))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
