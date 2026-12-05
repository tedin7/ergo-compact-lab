#!/usr/bin/env python3
"""Unit and E2E tests for assembler/upload_drive_to_hf_sharded.py."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_gguf_for_llamacpp import (
    DEFAULT_ALIGNMENT,
    align_up,
    min_source_offset_for_shards,
    plan_shards,
    read_gguf_header,
    write_gguf_shard,
)
from test_convert_gguf_for_llamacpp import _build_e2e_ds4_gguf
from upload_drive_to_hf_sharded import (
    ChunkedDriveReader,
    run_upload_pipeline,
    verify_shard_file,
)


def _split_file_into_fake_drive_chunks(src_file: Path, chunks_root: Path, n_chunks: int = 4) -> Dict[str, Any]:
    """Split src_file into n_chunks fake Drive chunks and write manifest.json."""
    raw = src_file.read_bytes()
    total_bytes = len(raw)
    chunk_dir = chunks_root / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = (total_bytes + n_chunks - 1) // n_chunks
    chunks_meta: List[Dict[str, Any]] = []
    offset = 0
    idx = 0
    while offset < total_bytes:
        piece = raw[offset : offset + chunk_size]
        name = f"ergo-synth.gguf.part{idx:02d}"
        (chunk_dir / name).write_bytes(piece)
        chunks_meta.append(
            {
                "index": idx,
                "name": name,
                "offset": offset,
                "size": len(piece),
                "sha256": hashlib.sha256(piece).hexdigest(),
            }
        )
        offset += len(piece)
        idx += 1

    manifest = {
        "filename": src_file.name,
        "total_bytes": total_bytes,
        "n_chunks": len(chunks_meta),
        "chunks": chunks_meta,
    }
    (chunks_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def test_chunked_drive_reader_seek_read_and_size_check(tmp_path: Path) -> None:
    src_file = tmp_path / "source.bin"
    payload = bytes((i * 13 + 7) & 0xFF for i in range(1000))
    src_file.write_bytes(payload)

    chunks_root = tmp_path / "drive"
    manifest = _split_file_into_fake_drive_chunks(src_file, chunks_root, n_chunks=4)
    work_dir = tmp_path / "work"

    with ChunkedDriveReader(work_dir, local_chunks_dir=chunks_root) as reader:
        assert reader.seekable() is True
        assert reader.readable() is True
        assert reader.tell() == 0

        # Cross-chunk read from offset 100 across chunk boundary
        assert reader.seek(100, io.SEEK_SET) == 100
        assert reader.read(500) == payload[100:600]
        assert reader.tell() == 600

        # SEEK_CUR and SEEK_END
        assert reader.seek(-100, io.SEEK_CUR) == 500
        assert reader.seek(-50, io.SEEK_END) == len(payload) - 50
        assert reader.read() == payload[-50:]

        # Evict first two chunks
        first_two_end = manifest["chunks"][1]["offset"] + manifest["chunks"][1]["size"]
        evicted = reader.evict_unused(first_two_end)
        assert set(evicted).issubset({manifest["chunks"][0]["name"], manifest["chunks"][1]["name"]})
        assert not (work_dir / "chunks" / manifest["chunks"][0]["name"]).exists()
        assert not (work_dir / "chunks" / manifest["chunks"][1]["name"]).exists()

    # Corrupt a chunk's size and verify ChunkedDriveReader rejects it
    bad_chunk = chunks_root / "chunks" / manifest["chunks"][0]["name"]
    bad_chunk.write_bytes(b"short")
    work_dir_bad = tmp_path / "work_bad"
    with ChunkedDriveReader(work_dir_bad, local_chunks_dir=chunks_root) as reader:
        with pytest.raises(ValueError, match="size mismatch"):
            reader.read(10)


def test_chunked_drive_to_3_shards_evict_and_llama_cli_e2e(tmp_path: Path) -> None:
    """Split synthetic 3-layer [0, 8, 12] Ergo GGUF into 4 chunks, convert to 3 shards with eviction, run llama-cli."""
    llama_cli = Path("/tmp/llama-cpp-ergo/build/bin/llama-cli")
    if not llama_cli.is_file():
        pytest.skip("llama-cli not built")

    src_gguf = tmp_path / "ds4_e2e.gguf"
    total_payload = _build_e2e_ds4_gguf(src_gguf)
    chunks_root = tmp_path / "drive_chunks"
    manifest = _split_file_into_fake_drive_chunks(src_gguf, chunks_root, n_chunks=4)
    assert len(manifest["chunks"]) == 4

    target_max_bytes = align_up(int(total_payload * 0.42), DEFAULT_ALIGNMENT)
    work_dir = tmp_path / "work"
    shards_dir = tmp_path / "out_shards"

    with ChunkedDriveReader(work_dir, local_chunks_dir=chunks_root) as reader:
        plan = plan_shards(
            reader,
            reader.total_bytes,
            output_prefix=shards_dir / "Ergo-Synth",
            max_shard_bytes=target_max_bytes,
        )
        assert len(plan.shard_plans) == 3

        # Lazy per-shard fusion: planning + shard 1 must NOT download the final chunk (part03)
        shard1_path, _, sha1 = write_gguf_shard(reader, plan, 0, compute_sha256=True)
        assert sha1 is not None and len(sha1) == 64
        verify_shard_file(shard1_path, expected_split_no=0, expected_split_count=3)
        assert manifest["chunks"][3]["name"] not in reader.downloaded_chunks

        min_off_after_1 = min_source_offset_for_shards(plan, [1, 2])
        reader.evict_unused(min_off_after_1)
        for ch in manifest["chunks"]:
            if ch["offset"] + ch["size"] <= min_off_after_1:
                assert not (work_dir / "chunks" / ch["name"]).exists()

        # Write shards 2 and 3, then evict everything
        shard2_path, _, _ = write_gguf_shard(reader, plan, 1, compute_sha256=True)
        verify_shard_file(shard2_path, expected_split_no=1, expected_split_count=3)
        reader.evict_unused(min_source_offset_for_shards(plan, [2]))

        shard3_path, _, _ = write_gguf_shard(reader, plan, 2, compute_sha256=True)
        verify_shard_file(shard3_path, expected_split_no=2, expected_split_count=3)
        reader.evict_unused(min_source_offset_for_shards(plan, []))

        assert list((work_dir / "chunks").iterdir()) == []

    # Run REAL llama-cli on shard 1
    cli_proc = subprocess.run(
        [
            str(llama_cli),
            "-m",
            str(shard1_path),
            "-p",
            "a",
            "-n",
            "4",
            "--no-display-prompt",
            "--single-turn",
            "-c",
            "64",
            "--simple-io",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli_proc.returncode == 0, (
        f"llama-cli failed on streamed split shard 1 (rc={cli_proc.returncode}):\n"
        f"STDOUT:\n{cli_proc.stdout}\nSTDERR:\n{cli_proc.stderr}"
    )


class _FakeHfApi:
    """In-memory mock of huggingface_hub.HfApi supporting resume and transient upload failures."""

    def __init__(self, initial_files: List[str], fail_first_for: str) -> None:
        self.initial_files = list(initial_files)
        self.fail_first_for = fail_first_for
        self.failed_once = False
        self.uploaded: Dict[str, bytes] = {}
        self.commit_messages: Dict[str, str] = {}

    def list_repo_files(self, *, repo_id: str, repo_type: str = "model") -> List[str]:
        return list(self.initial_files)

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
    ) -> None:
        if path_in_repo == self.fail_first_for and not self.failed_once:
            self.failed_once = True
            raise RuntimeError("Simulated transient HF upload error")
        self.uploaded[path_in_repo] = Path(path_or_fileobj).read_bytes()
        self.commit_messages[path_in_repo] = commit_message


def test_run_upload_pipeline_resume_retry_and_sha256sums(tmp_path: Path) -> None:
    src_gguf = tmp_path / "ds4_e2e.gguf"
    total_payload = _build_e2e_ds4_gguf(src_gguf)
    chunks_root = tmp_path / "drive_chunks"
    _split_file_into_fake_drive_chunks(src_gguf, chunks_root, n_chunks=4)

    target_max_bytes = align_up(int(total_payload * 0.42), DEFAULT_ALIGNMENT)
    work_dir = tmp_path / "work"

    fake_api = _FakeHfApi(
        initial_files=["Ergo-Test-00001-of-00003.gguf"],
        fail_first_for="Ergo-Test-00002-of-00003.gguf",
    )
    sleep_calls: List[float] = []

    result = run_upload_pipeline(
        remote=None,
        local_chunks_dir=chunks_root,
        repo_id="Tomd7/Ergo-1.0-Compact-GGUF",
        prefix="Ergo-Test",
        max_shard_bytes=target_max_bytes,
        tokenizer_model=None,
        work_dir=work_dir,
        hf_api=fake_api,
        max_upload_retries=5,
        base_backoff_s=0.1,
        sleep_fn=sleep_calls.append,
    )

    assert result["total_shards"] == 3
    assert result["skipped_shards"] == [1]
    assert result["uploaded_shards"] == [2, 3]
    assert sleep_calls == [0.1]

    assert "Ergo-Test-00001-of-00003.gguf" not in fake_api.uploaded
    assert "Ergo-Test-00002-of-00003.gguf" in fake_api.uploaded
    assert "Ergo-Test-00003-of-00003.gguf" in fake_api.uploaded
    assert "SHA256SUMS.txt" in fake_api.uploaded

    assert fake_api.commit_messages["Ergo-Test-00002-of-00003.gguf"] == "Upload shard 2/3"
    assert fake_api.commit_messages["Ergo-Test-00003-of-00003.gguf"] == "Upload shard 3/3"

    # Local shards deleted, local chunks evicted
    assert list((work_dir / "shards").iterdir()) == []
    assert list((work_dir / "chunks").iterdir()) == []

    # Verify SHA256SUMS.txt matches uploaded shard bytes
    sums_text = fake_api.uploaded["SHA256SUMS.txt"].decode("utf-8")
    for fname in ("Ergo-Test-00002-of-00003.gguf", "Ergo-Test-00003-of-00003.gguf"):
        expected_hex = hashlib.sha256(fake_api.uploaded[fname]).hexdigest()
        assert f"{expected_hex}  {fname}" in sums_text

    # Verify uploaded shard 2 GGUF header via BytesIO
    kv_list, _, _, _ = read_gguf_header(io.BytesIO(fake_api.uploaded["Ergo-Test-00002-of-00003.gguf"]))
    kv_map = dict(kv_list)
    assert kv_map["split.no"].value == 1
    assert kv_map["split.count"].value == 3
