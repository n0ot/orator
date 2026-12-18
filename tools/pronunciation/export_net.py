import json, sys
from pathlib import Path
import torch as t
from wordnet import Spell, classes, evaluate


def export(file, out):
    r, h, state, a, b = t.load(file, weights_only=True)
    m = Spell(r, h)
    m.load_state_dict(state)
    m.eval()
    dat = bytearray()

    def floats(x):
        dat.extend(x.detach().numpy().astype("<f4").tobytes())

    floats(m.emb.weight)
    for layer in [m.net[0], m.net[3], m.net[6]]:
        # Store output channels contiguously for vectorized multiply-adds.
        scale = layer.weight.detach().abs().amax(dim=1) / 127
        q = (
            t.round(layer.weight.detach() / scale[:, None].clamp_min(1e-10))
            .clamp(-127, 127)
            .to(t.int8)
        )
        floats(scale)
        floats(layer.bias)
        dat.extend(q.T.contiguous().numpy().tobytes())
        layer.weight.data.copy_(q * scale[:, None])
    print(file, r, h, len(dat), a, b, "quantized dev", evaluate(m, 1)[:2])
    out.with_suffix(".bin").write_bytes(dat)
    out.with_suffix(".zig").write_text(
        "// Generated from CMUdict by export_net.py.\npub const radius = "
        + str(r)
        + ";\npub const width = "
        + str(h)
        + ";\npub const chunks = [_][]const u8{"
        + ",".join(json.dumps(q) for q in classes)
        + "};\n"
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
