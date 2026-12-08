# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer buffer sanity on 8 GPUs: every rank writes its id into word `rank` of
every peer's buffer through the IPC mappings; each rank then reads its own."""

import datetime
import os

import torch
import torch.distributed as dist

from vllm.models.ergo.amd.mono.common.peer import PeerBuffer, _DeviceBytes

rank = int(os.environ["RANK"])
torch.cuda.set_device(rank)
DEV = torch.device("cuda", rank)
dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=5))
group = dist.new_group(backend="gloo")
nbytes = int(os.environ.get("NBYTES", 25 << 20))
peer = PeerBuffer(nbytes, group, rank, 8, DEV)
offs = [0, nbytes // 2, nbytes - 4096]
for p, base in enumerate(peer.addresses.tolist()):
    for off in offs:
        v = torch.as_tensor(_DeviceBytes(base + off, 64), device=DEV).view(torch.int32)
        v[rank] = 1000 * rank + p + 1
torch.cuda.synchronize()
dist.barrier(group)
for off in offs:
    got = peer.bytes[off : off + 32].view(torch.int32).tolist()
    want = [1000 * r + rank + 1 for r in range(8)]
    print(f"rank {rank} off {off}: {'ok' if got == want else f'BAD {got}'}", flush=True)
peer.close()
