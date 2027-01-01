"""Single-thread character language modeling and packed CPU decode study."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from indra_bit_engine import TieredLinear

SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def dataset(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected the documented Tiny Shakespeare corpus")
    ids = torch.tensor(list(raw)).unique(return_inverse=True)[1]
    return [part.unfold(0, 17, 1) for part in
            (ids[:900000], ids[900000:950000], ids[950000:])]


def model():
    return nn.Sequential(nn.Embedding(65, 32), nn.Flatten(), nn.Linear(512, 512),
                         nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 65))


def train(data, checkpoint):
    torch.manual_seed(42)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for step in range(2000):
        batch = data[torch.randint(len(data), (256,))]
        loss = nn.functional.cross_entropy(net(batch[:, :-1]), batch[:, -1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(step, loss.item(), flush=True)
    torch.save(net.state_dict(), checkpoint)


@torch.inference_mode()
def study(args, calibration, test):
    net = model().eval()
    net.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    report = dict(torch=str(torch.__version__), python=platform.python_version(),
                  threads=torch.get_num_threads(), corpus_sha256=SHA, targets=len(test),
                  cpu=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text()
                            .splitlines() if s.startswith('model name')), 'unknown'), runs={})
    for name, method, frac in [('fp32', None, 0), ('minmax', 'minmax', 0),
                               ('refit', 'calibrated-refit', 0),
                               ('mixed', 'calibrated-refit', 0.05)]:
        import copy
        candidate = copy.deepcopy(net)
        if method:
            for i in (2, 4, 6):
                layer = net[i]
                x = net[:i](calibration[::256, :-1]) if method != 'minmax' else None
                candidate[i] = TieredLinear(layer.weight, frac, 64, layer.bias,
                                            quantizer=method, calibration=x)
        logits = torch.cat([candidate(b[:, :-1]) for b in test.split(2048)])
        loss = nn.functional.cross_entropy(logits, test[:, -1])
        row = dict(bytes=sum(t.numel()*t.element_size() for t in candidate.state_dict().values()),
                   character_ppl=loss.exp().item(),
                   accuracy=(logits.argmax(1) == test[:, -1]).float().mean().item())
        for mode in (['reference', 'packed'] if method else ['dense']):
            for layer in candidate:
                if isinstance(layer, TieredLinear):
                    layer.cpu_fused = mode == 'packed'
            inputs = [b[:, :-1] for b in test[:256].split(1)]
            single = torch.cat([candidate(b) for b in inputs[:32]])
            torch.testing.assert_close(single, logits[:32], atol=1e-4, rtol=1e-4)
            timings = []
            for b in inputs:
                start = time.perf_counter_ns()
                candidate(b)
                timings.append((time.perf_counter_ns() - start)/1000)
            row[mode] = dict(p50_us=statistics.median(timings),
                             p95_us=sorted(timings)[243],
                             max_abs_delta=(single-logits[:32]).abs().max().item(),
                             samples_us=timings)
        report['runs'][name] = row
        print(name, row['character_ppl'], row['bytes'], row[mode]['p50_us'], flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("checkpoint")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", default="cpu-results.json")
    args = parser.parse_args()
    training, calibration, test = dataset(args.corpus)
    if args.train:
        train(training, args.checkpoint)
    study(args, calibration, test)
