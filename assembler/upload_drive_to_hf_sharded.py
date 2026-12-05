#!/usr/bin/env python3
"""Stream-convert a chunked ds4 Ergo GGUF from Google Drive and upload sharded llama.cpp GGUFs to Hugging Face.

Peak local disk stays bounded (< 48 GB for a 207.50 GB model in 21 GB shards + 6.48 GB chunks)
by downloading Drive chunks on demand, computing lazy per-shard residual-gate F32 pre-fusion,
verifying and uploading each shard with streaming SHA256, deleting the local shard, and
evicting Drive chunks no longer needed by remaining shards.
"""

from __future__ import annotations

import argparse
import bisect
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_gguf_for_llamacpp import (
    DEFAULT_CHUNK_BYTES,
    min_source_offset_for_shards,
    plan_shards,
    read_gguf_header,
    write_gguf_shard,
)


class ChunkedDriveReader(io.RawIOBase):
    """Seekable read-only binary stream over a chunked GGUF stored on rclone remote or local dir."""

    def __init__(
        self,
        work_dir: Path | str,
        *,
        remote: Optional[str] = None,
        local_chunks_dir: Optional[Path | str] = None,
        rclone_retries: int = 5,
    ) -> None:
        super().__init__()
        if remote is None and local_chunks_dir is None:
            raise ValueError("Specify either remote or local_chunks_dir")
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir = self.work_dir / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.remote = remote.rstrip("/") if remote is not None else None
        self.local_chunks_dir = Path(local_chunks_dir) if local_chunks_dir is not None else None
        self.rclone_retries = rclone_retries

        manifest_path = self.work_dir / "manifest.json"
        if self.local_chunks_dir is not None:
            src_manifest = self.local_chunks_dir / "manifest.json"
            if not src_manifest.is_file():
                raise FileNotFoundError(f"manifest.json not found in {self.local_chunks_dir}")
            manifest = json.loads(src_manifest.read_text(encoding="utf-8"))
        else:
            if not manifest_path.is_file():
                self._rclone_copyto(f"{self.remote}/manifest.json", manifest_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.total_bytes = int(manifest["total_bytes"])
        raw_chunks = sorted(manifest["chunks"], key=lambda c: int(c["offset"]))
        self.chunks: List[Dict[str, Any]] = [
            {
                "index": int(c["index"]),
                "name": str(c["name"]),
                "offset": int(c["offset"]),
                "size": int(c["size"]),
                "sha256": c.get("sha256"),
            }
            for c in raw_chunks
        ]
        self._offsets: List[int] = [c["offset"] for c in self.chunks]
        self._pos = 0
        self._open_chunk_idx: Optional[int] = None
        self._open_fh: Optional[Any] = None
        self.downloaded_chunks: List[str] = []
        self.evicted_chunks: List[str] = []

    def _rclone_copyto(self, src: str, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        part_path = dst.with_name(dst.name + ".part")
        if part_path.exists():
            part_path.unlink()
        cmd = ["rclone", "copyto", src, str(part_path), "--retries", str(self.rclone_retries)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if part_path.exists():
                part_path.unlink()
            raise RuntimeError(
                f"rclone copyto failed (rc={proc.returncode}) for {src}: {proc.stderr.strip()}"
            )
        os.replace(part_path, dst)

    def _ensure_chunk(self, chunk: Dict[str, Any]) -> Path:
        local_path = self.chunks_dir / chunk["name"]
        expected_size = int(chunk["size"])
        if local_path.is_file():
            actual_size = local_path.stat().st_size
            if actual_size == expected_size:
                return local_path
            local_path.unlink()

        if self.local_chunks_dir is not None:
            candidate_sub = self.local_chunks_dir / "chunks" / chunk["name"]
            candidate_flat = self.local_chunks_dir / chunk["name"]
            src_path = candidate_sub if candidate_sub.is_file() else candidate_flat
            if not src_path.is_file():
                raise FileNotFoundError(f"Local chunk not found: {candidate_sub} or {candidate_flat}")
            part_path = local_path.with_name(local_path.name + ".part")
            shutil.copyfile(src_path, part_path)
            os.replace(part_path, local_path)
        else:
            self._rclone_copyto(f"{self.remote}/chunks/{chunk['name']}", local_path)

        actual_size = local_path.stat().st_size
        if actual_size != expected_size:
            local_path.unlink(missing_ok=True)
            raise ValueError(
                f"Chunk {chunk['name']} size mismatch: expected {expected_size}, got {actual_size}"
            )
        self.downloaded_chunks.append(chunk["name"])
        return local_path

    def _get_chunk_fh(self, chunk: Dict[str, Any]) -> Any:
        c_idx = int(chunk["index"])
        if self._open_chunk_idx == c_idx and self._open_fh is not None:
            return self._open_fh
        if self._open_fh is not None:
            self._open_fh.close()
            self._open_fh = None
            self._open_chunk_idx = None
        local_path = self._ensure_chunk(chunk)
        self._open_fh = local_path.open("rb")
        self._open_chunk_idx = c_idx
        return self._open_fh

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.total_bytes + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.total_bytes or size == 0:
            return b""
        if size is None or size < 0:
            to_read = self.total_bytes - self._pos
        else:
            to_read = min(size, self.total_bytes - self._pos)

        parts: List[bytes] = []
        remaining = to_read
        while remaining > 0:
            idx = bisect.bisect_right(self._offsets, self._pos) - 1
            if idx < 0 or idx >= len(self.chunks):
                raise EOFError(f"Byte offset {self._pos} outside manifest chunks")
            chunk = self.chunks[idx]
            c_start = int(chunk["offset"])
            c_size = int(chunk["size"])
            c_end = c_start + c_size
            if self._pos >= c_end:
                raise EOFError(f"Byte offset {self._pos} falls in gap after chunk {chunk['name']}")

            fh = self._get_chunk_fh(chunk)
            in_chunk_offset = self._pos - c_start
            want = min(remaining, c_end - self._pos)
            fh.seek(in_chunk_offset)
            data = fh.read(want)
            if len(data) != want:
                raise EOFError(
                    f"Short read from chunk {chunk['name']} at offset {in_chunk_offset}: "
                    f"expected {want}, got {len(data)}"
                )
            self._pos += len(data)
            remaining -= len(data)
            if remaining == 0 and not parts:
                return data
            parts.append(data)
        return b"".join(parts)

    def evict_unused(self, min_needed_byte_offset: int) -> List[str]:
        """Delete locally cached chunks whose byte range ends at or before min_needed_byte_offset."""
        evicted_now: List[str] = []
        for chunk in self.chunks:
            if int(chunk["offset"]) + int(chunk["size"]) <= min_needed_byte_offset:
                c_idx = int(chunk["index"])
                if self._open_chunk_idx == c_idx and self._open_fh is not None:
                    self._open_fh.close()
                    self._open_fh = None
                    self._open_chunk_idx = None
                local_path = self.chunks_dir / chunk["name"]
                if local_path.is_file():
                    local_path.unlink()
                    evicted_now.append(chunk["name"])
                    self.evicted_chunks.append(chunk["name"])
        return evicted_now

    def close(self) -> None:
        if self._open_fh is not None:
            self._open_fh.close()
            self._open_fh = None
            self._open_chunk_idx = None
        super().close()


def verify_shard_file(shard_path: Path, expected_split_no: int, expected_split_count: int) -> None:
    """Verify GGUF magic/version and split.no / split.count metadata in a written shard."""
    with shard_path.open("rb") as f_shard:
        kv_list, _, _, _ = read_gguf_header(f_shard)
    kv_map = dict(kv_list)
    if "split.no" not in kv_map or "split.count" not in kv_map:
        raise ValueError(f"Missing split.no/split.count in {shard_path}")
    actual_no = int(kv_map["split.no"].value)
    actual_count = int(kv_map["split.count"].value)
    if actual_no != expected_split_no or actual_count != expected_split_count:
        raise ValueError(
            f"Split metadata mismatch in {shard_path}: "
            f"got split.no={actual_no}, split.count={actual_count}, "
            f"expected split.no={expected_split_no}, split.count={expected_split_count}"
        )


def upload_with_retry(
    api: Any,
    *,
    local_path: Path,
    path_in_repo: str,
    repo_id: str,
    commit_message: str,
    max_retries: int = 5,
    base_backoff_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Upload a file to Hugging Face Hub with exponential backoff retries."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
            return
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = base_backoff_s * (2**attempt)
            print(
                f"[retry {attempt + 1}/{max_retries}] upload_file failed for {path_in_repo}: {exc}; "
                f"sleeping {delay:.1f}s",
                flush=True,
            )
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _load_sha256sums(path: Path) -> Dict[str, str]:
    sums: Dict[str, str] = {}
    if not path.is_file():
        return sums
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            digest, filename = parts
            sums[filename.strip()] = digest.strip()
    return sums


def _save_sha256sums(path: Path, sums: Dict[str, str]) -> None:
    lines = [f"{sums[name]}  {name}\n" for name in sorted(sums)]
    path.write_text("".join(lines), encoding="utf-8")


def run_upload_pipeline(
    *,
    remote: Optional[str],
    local_chunks_dir: Optional[Path | str],
    repo_id: str,
    prefix: str,
    max_shard_bytes: int,
    tokenizer_model: Optional[Path | str],
    work_dir: Path | str,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    dry_run: bool = False,
    hf_api: Optional[Any] = None,
    max_upload_retries: int = 5,
    base_backoff_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Plan, stream-convert, verify, upload, and evict chunks for all shards."""
    work_path = Path(work_dir)
    shards_dir = work_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    sha256sums_path = work_path / "SHA256SUMS.txt"

    if hf_api is None and not dry_run:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        hf_api = HfApi()

    t_start = time.monotonic()
    with ChunkedDriveReader(
        work_path,
        remote=remote,
        local_chunks_dir=local_chunks_dir,
    ) as reader:
        plan = plan_shards(
            reader,
            reader.total_bytes,
            output_prefix=shards_dir / prefix,
            max_shard_bytes=max_shard_bytes,
            tokenizer_model=tokenizer_model,
        )
        total_shards = len(plan.shard_plans)

        if dry_run:
            return {
                "total_shards": total_shards,
                "total_tensors": plan.tensors_total,
                "shards": [
                    {
                        "shard_idx": s.shard_idx,
                        "out_path": s.out_path,
                        "n_tensors": s.n_tensors,
                        "bytes": s.bytes,
                    }
                    for s in plan.shard_plans
                ],
            }

        existing_files = set(hf_api.list_repo_files(repo_id=repo_id, repo_type="model"))
        pending_indices = [
            s_idx
            for s_idx, sp in enumerate(plan.shard_plans)
            if Path(sp.out_path).name not in existing_files
        ]
        skipped_shards = [
            sp.shard_idx for s_idx, sp in enumerate(plan.shard_plans) if s_idx not in pending_indices
        ]
        if skipped_shards:
            print(
                f"Resuming: skipping already-uploaded shards {skipped_shards}; "
                f"pending={[i + 1 for i in pending_indices]}",
                flush=True,
            )

        sha256sums = _load_sha256sums(sha256sums_path)
        uploaded_shards: List[int] = []

        for pos, s_idx in enumerate(pending_indices):
            k = s_idx + 1
            shard_plan = plan.shard_plans[s_idx]
            shard_path = Path(shard_plan.out_path)
            shard_name = shard_path.name
            t_shard = time.monotonic()

            _, bytes_written, sha256_hex = write_gguf_shard(
                reader,
                plan,
                s_idx,
                out_path=shard_path,
                chunk_bytes=chunk_bytes,
                compute_sha256=True,
            )
            assert sha256_hex is not None

            verify_shard_file(shard_path, expected_split_no=s_idx, expected_split_count=total_shards)

            upload_with_retry(
                hf_api,
                local_path=shard_path,
                path_in_repo=shard_name,
                repo_id=repo_id,
                commit_message=f"Upload shard {k}/{total_shards}",
                max_retries=max_upload_retries,
                base_backoff_s=base_backoff_s,
                sleep_fn=sleep_fn,
            )

            shard_path.unlink()
            sha256sums[shard_name] = sha256_hex
            _save_sha256sums(sha256sums_path, sha256sums)

            remaining_indices = pending_indices[pos + 1 :]
            min_needed_offset = min_source_offset_for_shards(plan, remaining_indices)
            evicted = reader.evict_unused(min_needed_offset)

            free_gb = shutil.disk_usage(work_path).free / (1024**3)
            shard_elapsed = time.monotonic() - t_shard
            total_elapsed = time.monotonic() - t_start
            print(
                f"[{k}/{total_shards}] Uploaded {shard_name} ({bytes_written / (1024**3):.2f} GiB, "
                f"sha256={sha256_hex[:12]}...) in {shard_elapsed:.1f}s "
                f"(total={total_elapsed:.1f}s, evicted={len(evicted)} chunks, free_disk={free_gb:.2f} GiB)",
                flush=True,
            )
            uploaded_shards.append(k)

        if sha256sums_path.is_file() and (uploaded_shards or "SHA256SUMS.txt" not in existing_files):
            upload_with_retry(
                hf_api,
                local_path=sha256sums_path,
                path_in_repo="SHA256SUMS.txt",
                repo_id=repo_id,
                commit_message="Upload SHA256SUMS.txt",
                max_retries=max_upload_retries,
                base_backoff_s=base_backoff_s,
                sleep_fn=sleep_fn,
            )

        return {
            "total_shards": total_shards,
            "uploaded_shards": uploaded_shards,
            "skipped_shards": skipped_shards,
            "downloaded_chunks": list(reader.downloaded_chunks),
            "evicted_chunks": list(reader.evicted_chunks),
            "sha256sums": sha256sums,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream-convert chunked ds4 Ergo GGUF from Drive and upload sharded llama.cpp GGUFs to HF."
    )
    parser.add_argument(
        "--remote",
        default="gdrive:Modelli/ergo-compact-h-v2",
        help="rclone remote directory containing manifest.json and chunks/",
    )
    parser.add_argument(
        "--local-chunks-dir",
        default=None,
        help="Optional local directory with manifest.json and chunks (offline testing instead of rclone)",
    )
    parser.add_argument("--repo-id", default="Tomd7/Ergo-1.0-Compact-GGUF", help="Target HF model repo ID")
    parser.add_argument("--prefix", default="Ergo-1.0-Compact", help="Output GGUF shard filename prefix")
    parser.add_argument(
        "--split-max-gb",
        type=float,
        default=None,
        help="Max GiB per shard (default: 21.0 unless --split-max-bytes is set)",
    )
    parser.add_argument(
        "--split-max-bytes",
        type=int,
        default=None,
        help="Max bytes per shard (mutually exclusive with --split-max-gb)",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="Optional SentencePiece tokenizer.model path",
    )
    parser.add_argument(
        "--work-dir",
        default="/var/tmp/ergo_hf_work",
        help="Working directory for temporary chunks, shards, and SHA256SUMS.txt",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=DEFAULT_CHUNK_BYTES,
        help=f"Streaming copy buffer size in bytes (default: {DEFAULT_CHUNK_BYTES})",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan shards without writing or uploading")
    args = parser.parse_args(argv)

    if args.split_max_gb is not None and args.split_max_bytes is not None:
        parser.error("Specify at most one of --split-max-gb or --split-max-bytes")

    if args.split_max_bytes is not None:
        max_shard_bytes = args.split_max_bytes
    else:
        split_gb = 21.0 if args.split_max_gb is None else args.split_max_gb
        max_shard_bytes = int(split_gb * (1024**3))

    remote = None if args.local_chunks_dir is not None else args.remote
    summary = run_upload_pipeline(
        remote=remote,
        local_chunks_dir=args.local_chunks_dir,
        repo_id=args.repo_id,
        prefix=args.prefix,
        max_shard_bytes=max_shard_bytes,
        tokenizer_model=args.tokenizer_model,
        work_dir=args.work_dir,
        chunk_bytes=args.chunk_bytes,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
